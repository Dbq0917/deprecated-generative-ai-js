/**
 * @license
 * Copyright 2024 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import {
  Content,
  GenerateContentResponse,
  POSSIBLE_ROLES,
  Part,
} from "../../types";
import { GoogleGenerativeAIError } from "../errors";

type Role = (typeof POSSIBLE_ROLES)[number];

// https://ai.google.dev/api/rest/v1beta/Content#part

const VALID_PART_FIELDS: Array<keyof Part> = [
  "text",
  "inlineData",
  "functionCall",
  "functionResponse",
  "executableCode",
  "codeExecutionResult",
];

const VALID_PARTS_PER_ROLE: { [key in Role]: Array<keyof Part> } = {
  user: ["text", "inlineData"],
  function: ["functionResponse"],
  model: ["text", "functionCall", "executableCode", "codeExecutionResult"],
  // System instructions shouldn't be in history anyway.
  system: ["text"],
};

export function validateChatHistory(history: Content[]): void {
  let prevContent = false;
  for (const currContent of history) {
    const { role, parts } = currContent as { role: Role; parts: Part[] };
    if (!prevContent && role !== "user") {
      throw new GoogleGenerativeAIError(
        `First content should be with role 'user', got ${role}`,
      );
    }
    if (!POSSIBLE_ROLES.includes(role)) {
      throw new GoogleGenerativeAIError(
        `Each item should include role field. Got ${role} but valid roles are: ${JSON.stringify(
          POSSIBLE_ROLES,
        )}`,
      );
    }

    if (!Array.isArray(parts)) {
      throw new GoogleGenerativeAIError(
        "Content should have 'parts' property with an array of Parts",
      );
    }

    if (parts.length === 0) {
      throw new GoogleGenerativeAIError(
        "Each Content should have at least one part",
      );
    }

    const countFields: Record<keyof Part, number> = {
      text: 0,
      inlineData: 0,
      functionCall: 0,
      functionResponse: 0,
      fileData: 0,
      executableCode: 0,
      codeExecutionResult: 0,
    };

    for (const part of parts) {
      for (const key of VALID_PART_FIELDS) {
        if (key in part) {
          countFields[key] += 1;
        }
      }
    }
    const validParts = VALID_PARTS_PER_ROLE[role];
    for (const key of VALID_PART_FIELDS) {
      if (!validParts.includes(key) && countFields[key] > 0) {
        throw new GoogleGenerativeAIError(
          `Content with role '${role}' can't contain '${key}' part`,
        );
      }
    }

    prevContent = true;
  }
}

/**
 * Deep-copies chat history. `Content`/`Part` values are plain JSON data
 * (text, base64 blobs, function call/response payloads), so a JSON round
 * trip gives an isolated copy: callers may sort, splice or mutate the
 * returned history without touching the session's internal state.
 * @public
 */
export function cloneChatHistory(history: Content[]): Content[] {
  return JSON.parse(JSON.stringify(history)) as Content[];
}

/**
 * A conversation round is one user turn plus everything that belongs to
 * it (the model answer, function calls, function responses and the final
 * model reply) up to the next user turn. Keeping rounds as the trimming
 * unit guarantees a question is never separated from its answer.
 * @public
 */
export function groupHistoryIntoRounds(history: Content[]): Content[][] {
  const rounds: Content[][] = [];
  for (const content of history) {
    if (content.role === "user" || rounds.length === 0) {
      rounds.push([content]);
    } else {
      rounds[rounds.length - 1].push(content);
    }
  }
  return rounds;
}

/**
 * Returns a copy of `history` containing at most `maxRounds` complete
 * rounds, keeping the newest rounds and dropping the oldest first.
 * Question/answer pairs (and tool-call chains) are never split.
 * @public
 */
export function trimHistoryToRounds(
  history: Content[],
  maxRounds: number,
): Content[] {
  const rounds = groupHistoryIntoRounds(history);
  if (maxRounds >= rounds.length) {
    return history.slice();
  }
  if (maxRounds <= 0) {
    return [];
  }
  const keptRounds = rounds.slice(rounds.length - maxRounds);
  const trimmed: Content[] = [];
  for (const round of keptRounds) {
    for (const content of round) {
      trimmed.push(content);
    }
  }
  return trimmed;
}

/**
 * Rough token estimate for one content item. The SDK does not do local
 * tokenization; the ~4 characters per token heuristic is only used to keep
 * trimming conservative and deterministic when no exact counter is used.
 * @public
 */
export function estimateContentTokens(content: Content): number {
  let characters = 0;
  for (const part of content.parts) {
    if (typeof part.text === "string") {
      characters += part.text.length;
    }
    if (part.inlineData?.data) {
      characters += part.inlineData.data.length;
    }
    if (part.functionCall?.args) {
      characters += JSON.stringify(part.functionCall.args).length;
    }
    if (part.functionResponse?.response) {
      characters += JSON.stringify(part.functionResponse.response).length;
    }
    if (part.executableCode?.code) {
      characters += part.executableCode.code.length;
    }
  }
  return Math.max(1, Math.ceil(characters / 4));
}

/**
 * Rough token estimate for a history (or a single round, since both are
 * `Content[]`).
 * @public
 */
export function estimateHistoryTokens(history: Content[]): number {
  let total = 0;
  for (const content of history) {
    total += estimateContentTokens(content);
  }
  return total;
}

/**
 * Trims `history` so that the kept complete rounds fit within
 * `maxTokens`. Rounds are removed from the oldest first. The newest round
 * is always kept whole even if it alone exceeds the budget, because
 * splitting a question from its answer would produce an invalid request.
 *
 * @param estimateTokens - optional estimator for a single round; defaults
 * to {@link estimateHistoryTokens}.
 * @public
 */
export function trimHistoryToTokenLimit(
  history: Content[],
  maxTokens: number,
  estimateTokens: (round: Content[]) => number = estimateHistoryTokens,
): Content[] {
  if (maxTokens <= 0) {
    return [];
  }
  const rounds = groupHistoryIntoRounds(history);
  const keptRounds: Content[][] = [];
  let usedTokens = 0;
  for (let index = rounds.length - 1; index >= 0; index -= 1) {
    const round = rounds[index];
    const roundTokens = estimateTokens(round);
    if (usedTokens + roundTokens > maxTokens && keptRounds.length > 0) {
      break;
    }
    keptRounds.unshift(round);
    usedTokens += roundTokens;
  }
  const trimmed: Content[] = [];
  for (const round of keptRounds) {
    for (const content of round) {
      trimmed.push(content);
    }
  }
  return trimmed;
}

/**
 * Options for {@link trimChatHistory}.
 * @public
 */
export interface ChatHistoryTrimOptions {
  /** Keep at most this many newest complete rounds. */
  maxRounds?: number;
  /** Keep complete rounds whose estimated tokens fit this budget. */
  maxTokens?: number;
  /** Custom round token estimator used by the token budget. */
  estimateTokens?: (round: Content[]) => number;
}

/**
 * Applies whole-round trimming to a chat history: first the round count
 * limit (if set), then the token budget (if set). Never splits a user
 * question from its answer/tool chain and never mutates the input.
 * @public
 */
export function trimChatHistory(
  history: Content[],
  options: ChatHistoryTrimOptions,
): Content[] {
  let trimmed = history;
  if (options.maxRounds !== undefined) {
    trimmed = trimHistoryToRounds(trimmed, options.maxRounds);
  }
  if (options.maxTokens !== undefined) {
    trimmed = trimHistoryToTokenLimit(
      trimmed,
      options.maxTokens,
      options.estimateTokens,
    );
  }
  return trimmed;
}

/**
 * Returns true if the response is valid (could be appended to the history), flase otherwise.
 */
export function isValidResponse(response: GenerateContentResponse): boolean {
  if (response.candidates === undefined || response.candidates.length === 0) {
    return false;
  }
  const content = response.candidates[0]?.content;
  if (content === undefined) {
    return false;
  }
  if (content.parts === undefined || content.parts.length === 0) {
    return false;
  }
  for (const part of content.parts) {
    if (part === undefined || Object.keys(part).length === 0) {
      return false;
    }
    if (part.text !== undefined && part.text === "") {
      return false;
    }
  }
  return true;
}
