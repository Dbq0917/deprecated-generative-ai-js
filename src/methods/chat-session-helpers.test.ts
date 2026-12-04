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
  cloneChatHistory,
  estimateHistoryTokens,
  groupHistoryIntoRounds,
  isValidResponse,
  trimChatHistory,
  trimHistoryToRounds,
  trimHistoryToTokenLimit,
  validateChatHistory,
} from "./chat-session-helpers";
import { expect } from "chai";
import { Content, GenerateContentResponse } from "../../types";
import { GoogleGenerativeAIError } from "../errors";

function roundHistory(): Content[] {
  return [
    { role: "user", parts: [{ text: "q1" }] },
    {
      role: "model",
      parts: [{ functionCall: { name: "getWeather", args: { city: "BJ" } } }],
    },
    {
      role: "function",
      parts: [
        {
          functionResponse: {
            name: "getWeather",
            response: { temp: 20 },
          },
        },
      ],
    },
    { role: "model", parts: [{ text: "a1" }] },
    { role: "user", parts: [{ text: "q2" }] },
    { role: "model", parts: [{ text: "a2" }] },
    { role: "user", parts: [{ text: "q3" }] },
    { role: "model", parts: [{ text: "a3" }] },
  ];
}

describe("chat-session-helpers", () => {
  describe("validateChatHistory", () => {
    const TCS: Array<{ history: Content[]; isValid: boolean }> = [
      {
        history: [{ role: "user", parts: [{ text: "hi" }] }],
        isValid: true,
      },
      {
        history: [
          {
            role: "user",
            parts: [
              { text: "hi" },
              { inlineData: { mimeType: "image/jpeg", data: "base64==" } },
            ],
          },
        ],
        isValid: true,
      },
      {
        history: [
          { role: "user", parts: [{ text: "hi" }] },
          { role: "model", parts: [{ text: "hi" }, { text: "hi" }] },
        ],
        isValid: true,
      },
      {
        history: [
          { role: "user", parts: [{ text: "hi" }] },
          {
            role: "model",
            parts: [
              { functionCall: { name: "greet", args: { name: "user" } } },
            ],
          },
        ],
        isValid: true,
      },
      {
        history: [
          { role: "user", parts: [{ text: "hi" }] },
          {
            role: "model",
            parts: [
              { functionCall: { name: "greet", args: { name: "user" } } },
            ],
          },
          {
            role: "function",
            parts: [
              {
                functionResponse: { name: "greet", response: { name: "user" } },
              },
            ],
          },
        ],
        isValid: true,
      },
      {
        history: [
          { role: "user", parts: [{ text: "hi" }] },
          {
            role: "model",
            parts: [
              { functionCall: { name: "greet", args: { name: "user" } } },
            ],
          },
          {
            role: "function",
            parts: [
              {
                functionResponse: { name: "greet", response: { name: "user" } },
              },
            ],
          },
          {
            role: "model",
            parts: [{ text: "hi name" }],
          },
        ],
        isValid: true,
      },
      {
        //@ts-expect-error
        history: [{ role: "user", parts: "" }],
        isValid: false,
      },
      {
        //@ts-expect-error
        history: [{ role: "user" }],
        isValid: false,
      },
      {
        history: [{ role: "user", parts: [] }],
        isValid: false,
      },
      {
        history: [{ role: "model", parts: [{ text: "hi" }] }],
        isValid: false,
      },
      {
        history: [
          {
            role: "function",
            parts: [
              {
                functionResponse: { name: "greet", response: { name: "user" } },
              },
            ],
          },
        ],
        isValid: false,
      },
      {
        history: [
          { role: "user", parts: [{ text: "hi" }] },
          { role: "user", parts: [{ text: "hi" }] },
        ],
        isValid: true,
      },
      {
        history: [
          { role: "user", parts: [{ text: "hi" }] },
          { role: "model", parts: [{ text: "hi" }] },
          { role: "model", parts: [{ text: "hi" }] },
        ],
        isValid: true,
      },
      {
        // Two complete user/model rounds: the shape whole-round trimming
        // must keep question and answer together.
        history: [
          { role: "user", parts: [{ text: "第一轮问题" }] },
          { role: "model", parts: [{ text: "第一轮回答" }] },
          { role: "user", parts: [{ text: "第二轮问题" }] },
          { role: "model", parts: [{ text: "第二轮回答" }] },
        ],
        isValid: true,
      },
      {
        history: [
          { role: "model", parts: [{ text: "hi" }] },
          { role: "user", parts: [{ text: "hi" }] },
        ],
        isValid: false,
      },
    ];
    TCS.forEach((tc, index) => {
      it(`case ${index}`, () => {
        const fn = (): void => validateChatHistory(tc.history);
        if (tc.isValid) {
          expect(fn).to.not.throw();
        } else {
          expect(fn).to.throw(GoogleGenerativeAIError);
        }
      });
    });
  });
  describe("isValidResponse", () => {
    const testCases = [
      { name: "default response", response: {}, isValid: false },
      {
        name: "empty candidates",
        response: { candidates: [] } as GenerateContentResponse,
        isValid: false,
      },
      {
        name: "default candidates",
        response: { candidates: [{}] } as GenerateContentResponse,
        isValid: false,
      },
      {
        name: "default content",
        response: { candidates: [{ content: {} }] } as GenerateContentResponse,
        isValid: false,
      },
      {
        name: "empty parts",
        response: {
          candidates: [{ content: { parts: [] } }],
        } as GenerateContentResponse,
        isValid: false,
      },
      {
        name: "default part",
        response: {
          candidates: [{ content: { parts: [{}] } }],
        } as GenerateContentResponse,
        isValid: false,
      },
      {
        name: "part with empty text",
        response: {
          candidates: [{ content: { parts: [{ text: "" }] } }],
        } as GenerateContentResponse,
        isValid: false,
      },
      {
        name: "part with text",
        response: {
          candidates: [{ content: { parts: [{ text: "hello" }] } }],
        } as GenerateContentResponse,
        isValid: true,
      },
      {
        name: "part with function call",
        response: {
          candidates: [
            {
              content: {
                parts: [
                  { functionCall: { name: "foo", args: { input: "bar" } } },
                ],
              },
            },
          ],
        } as GenerateContentResponse,
        isValid: true,
      },
      {
        name: "part with function response",
        response: {
          candidates: [
            {
              content: {
                parts: [
                  {
                    functionResponse: {
                      name: "foo",
                      response: { output: "bar" },
                    },
                  },
                ],
              },
            },
          ],
        } as GenerateContentResponse,
        isValid: true,
      },
    ];

    testCases.forEach((testCase) => {
      it(testCase.name, () => {
        expect(isValidResponse(testCase.response)).to.eq(testCase.isValid);
      });
    });
  });

  describe("history round helpers", () => {
    it("cloneChatHistory returns an isolated deep copy", () => {
      const history = roundHistory();
      const clone = cloneChatHistory(history);
      expect(clone).to.not.equal(history);
      expect(clone).to.deep.equal(history);

      clone.sort((a, b) => (a.role < b.role ? 1 : -1));
      clone.push({ role: "user", parts: [{ text: "intruder" }] });
      clone[0].parts[0].text = "mutated";
      const nestedCall = clone[1].parts[0] as {
        functionCall?: { args?: { city?: string } };
      };
      if (nestedCall.functionCall?.args) {
        nestedCall.functionCall.args.city = "SH";
      }

      expect(history.map((content) => content.role)).to.deep.equal([
        "user",
        "model",
        "function",
        "model",
        "user",
        "model",
        "user",
        "model",
      ]);
      expect(history).to.have.length(8);
      expect((history[0].parts[0] as { text: string }).text).to.equal("q1");
      expect(
        (
          history[1].parts[0] as {
            functionCall: { args: { city: string } };
          }
        ).functionCall.args.city,
      ).to.equal("BJ");
    });

    it("groupHistoryIntoRounds keeps a tool chain inside its user round", () => {
      const rounds = groupHistoryIntoRounds(roundHistory());
      expect(rounds).to.have.length(3);
      expect(rounds[0].map((content) => content.role)).to.deep.equal([
        "user",
        "model",
        "function",
        "model",
      ]);
      expect(rounds[1].map((content) => content.role)).to.deep.equal([
        "user",
        "model",
      ]);
      expect(rounds[2].map((content) => content.role)).to.deep.equal([
        "user",
        "model",
      ]);
    });

    it("trimHistoryToRounds drops oldest whole rounds and never splits pairs", () => {
      const history = roundHistory();
      const trimmed = trimHistoryToRounds(history, 2);
      expect(trimmed).to.have.length(4);
      expect(trimmed.map((content) => content.role)).to.deep.equal([
        "user",
        "model",
        "user",
        "model",
      ]);
      expect((trimmed[0].parts[0] as { text: string }).text).to.equal("q2");
      expect((trimmed[1].parts[0] as { text: string }).text).to.equal("a2");
      expect((trimmed[2].parts[0] as { text: string }).text).to.equal("q3");
      expect((trimmed[3].parts[0] as { text: string }).text).to.equal("a3");
      validateChatHistory(trimmed);

      const newestOnly = trimHistoryToRounds(history, 1);
      expect(newestOnly.map((content) => content.parts[0])).to.deep.equal(
        history.slice(6).map((content) => content.parts[0]),
      );
      expect(trimHistoryToRounds(history, 0)).to.deep.equal([]);
      expect(trimHistoryToRounds(history, 100)).to.deep.equal(history.slice());
      expect(history).to.have.length(8);
    });

    it("trimHistoryToTokenLimit removes oldest rounds until the budget fits", () => {
      const history = roundHistory();
      const countRoundTokens = (round: Content[]): number => round.length * 10;

      const keepTwo = trimHistoryToTokenLimit(history, 40, countRoundTokens);
      expect(keepTwo).to.have.length(4);
      expect((keepTwo[0].parts[0] as { text: string }).text).to.equal("q2");
      expect(
        (keepTwo[keepTwo.length - 1].parts[0] as { text: string }).text,
      ).to.equal("a3");
      validateChatHistory(keepTwo);

      const keepNewest = trimHistoryToTokenLimit(history, 35, countRoundTokens);
      expect(keepNewest).to.have.length(2);
      expect((keepNewest[0].parts[0] as { text: string }).text).to.equal("q3");

      const oversizedRound = [
        { role: "user", parts: [{ text: "x".repeat(1000) }] },
        { role: "model", parts: [{ text: "y".repeat(1000) }] },
      ] as Content[];
      const keptWhole = trimHistoryToTokenLimit(
        oversizedRound,
        1,
        estimateHistoryTokens,
      );
      expect(keptWhole).to.deep.equal(oversizedRound);
    });

    it("trimChatHistory composes round and token limits without mutating input", () => {
      const history = roundHistory();
      const trimmed = trimChatHistory(history, {
        maxRounds: 2,
        maxTokens: 30,
        estimateTokens: (round) => round.length * 10,
      });
      expect(trimmed.map((content) => content.role)).to.deep.equal([
        "user",
        "model",
      ]);
      expect((trimmed[0].parts[0] as { text: string }).text).to.equal("q3");
      expect(history).to.have.length(8);
      expect(trimChatHistory(history, {})).to.have.length(8);
    });
  });
});
