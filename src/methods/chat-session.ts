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
  GenerateContentRequest,
  GenerateContentResponse,
  GenerateContentResult,
  GenerateContentStreamResult,
  Part,
  RequestOptions,
  SingleRequestOptions,
  StartChatParams,
} from "../../types";
import { formatNewContent } from "../requests/request-helpers";
import { formatBlockErrorMessage } from "../requests/response-helpers";
import {
  cloneChatHistory,
  isValidResponse,
  trimChatHistory,
  validateChatHistory,
} from "./chat-session-helpers";
import { generateContent, generateContentStream } from "./generate-content";

/**
 * Do not log a message for this error.
 */
const SILENT_ERROR = "SILENT_ERROR";

/**
 * ChatSession class that enables sending chat messages and stores
 * history of sent and received messages so far.
 *
 * @public
 */
export class ChatSession {
  private _apiKey: string;
  private _history: Content[] = [];
  private _sendPromise: Promise<void> = Promise.resolve();

  constructor(
    apiKey: string,
    public model: string,
    public params?: StartChatParams,
    private _requestOptions: RequestOptions = {},
  ) {
    this._apiKey = apiKey;
    if (params?.history) {
      validateChatHistory(params.history);
      // Keep an isolated copy: the caller's array (and any later sorting or
      // mutation of it) must never become part of the session state.
      this._history = cloneChatHistory(params.history);
    }
  }

  /**
   * Gets the chat history so far. Blocked prompts are not added to history.
   * Blocked candidates are not added to history, nor are the prompts that
   * generated them.
   *
   * The returned array is a deep copy: sorting, splicing or mutating it
   * (including nested parts) has no effect on the session's internal
   * history or on later requests.
   */
  async getHistory(): Promise<Content[]> {
    await this._sendPromise;
    return cloneChatHistory(this._history);
  }

  /**
   * Builds the contents for the next request. The committed history is
   * projected through whole-round trimming (oldest rounds first, never
   * splitting a question from its answer), and the new user content is
   * appended as the pending round. The internal history is never mutated.
   */
  private buildRequestContents(newContent: Content): Content[] {
    const trimmedHistory = trimChatHistory(this._history, {
      maxRounds: this.params?.historyMaxRounds,
      maxTokens: this.params?.historyMaxTokens,
    });
    return [...trimmedHistory, newContent];
  }

  /**
   * Commits one complete Q&A round atomically. Both the user content and
   * the model response are pushed synchronously, and this only runs after
   * the response (or the full aggregated stream) has finished. A failed,
   * interrupted or blocked round is never committed, so a resend cannot
   * duplicate the previous question.
   */
  private commitCompletedRound(
    newContent: Content,
    response: GenerateContentResponse,
    caller: "sendMessage()" | "sendMessageStream()",
  ): void {
    if (!isValidResponse(response)) {
      const blockErrorMessage = formatBlockErrorMessage(response);
      if (blockErrorMessage) {
        console.warn(
          `${caller} was unsuccessful. ${blockErrorMessage}. Inspect response object for details.`,
        );
      }
      return;
    }
    const responseContent: Content = {
      parts: [],
      // Response seems to come back without a role set.
      role: "model",
      ...response.candidates?.[0]?.content,
    };
    if (!responseContent.role) {
      responseContent.role = "model";
    }
    this._history.push(newContent);
    this._history.push(responseContent);
  }

  /**
   * Sends a chat message and receives a non-streaming
   * {@link GenerateContentResult}.
   *
   * Fields set in the optional {@link SingleRequestOptions} parameter will
   * take precedence over the {@link RequestOptions} values provided to
   * {@link GoogleGenerativeAI.getGenerativeModel }.
   */
  async sendMessage(
    request: string | Array<string | Part>,
    requestOptions: SingleRequestOptions = {},
  ): Promise<GenerateContentResult> {
    await this._sendPromise;
    const newContent = formatNewContent(request);
    const generateContentRequest: GenerateContentRequest = {
      safetySettings: this.params?.safetySettings,
      generationConfig: this.params?.generationConfig,
      tools: this.params?.tools,
      toolConfig: this.params?.toolConfig,
      systemInstruction: this.params?.systemInstruction,
      cachedContent: this.params?.cachedContent,
      contents: this.buildRequestContents(newContent),
    };
    const chatSessionRequestOptions: SingleRequestOptions = {
      ...this._requestOptions,
      ...requestOptions,
    };
    let finalResult;
    // Add onto the chain.
    this._sendPromise = this._sendPromise
      .then(() =>
        generateContent(
          this._apiKey,
          this.model,
          generateContentRequest,
          chatSessionRequestOptions,
        ),
      )
      .then((result) => {
        this.commitCompletedRound(newContent, result.response, "sendMessage()");
        finalResult = result;
      })
      .catch((e) => {
        // Resets _sendPromise to avoid subsequent calls failing and throw error.
        this._sendPromise = Promise.resolve();
        throw e;
      });
    await this._sendPromise;
    return finalResult;
  }

  /**
   * Sends a chat message and receives the response as a
   * {@link GenerateContentStreamResult} containing an iterable stream
   * and a response promise.
   *
   * Fields set in the optional {@link SingleRequestOptions} parameter will
   * take precedence over the {@link RequestOptions} values provided to
   * {@link GoogleGenerativeAI.getGenerativeModel }.
   */
  async sendMessageStream(
    request: string | Array<string | Part>,
    requestOptions: SingleRequestOptions = {},
  ): Promise<GenerateContentStreamResult> {
    await this._sendPromise;
    const newContent = formatNewContent(request);
    const generateContentRequest: GenerateContentRequest = {
      safetySettings: this.params?.safetySettings,
      generationConfig: this.params?.generationConfig,
      tools: this.params?.tools,
      toolConfig: this.params?.toolConfig,
      systemInstruction: this.params?.systemInstruction,
      cachedContent: this.params?.cachedContent,
      contents: this.buildRequestContents(newContent),
    };
    const chatSessionRequestOptions: SingleRequestOptions = {
      ...this._requestOptions,
      ...requestOptions,
    };
    const streamPromise = generateContentStream(
      this._apiKey,
      this.model,
      generateContentRequest,
      chatSessionRequestOptions,
    );

    // Add onto the chain.
    this._sendPromise = this._sendPromise
      .then(() => streamPromise)
      // This must be handled to avoid unhandled rejection, but jump
      // to the final catch block with a label to not log this error.
      .catch((_ignored) => {
        throw new Error(SILENT_ERROR);
      })
      .then((streamResult) => streamResult.response)
      .then((response) => {
        // Only reached once the aggregated stream promise resolves, i.e.
        // the whole stream finished; the round is committed as a unit.
        this.commitCompletedRound(newContent, response, "sendMessageStream()");
      })
      .catch((e) => {
        // Errors in streamPromise are already catchable by the user as
        // streamPromise is returned.
        // Avoid duplicating the error message in logs.
        if (e.message !== SILENT_ERROR) {
          // Users do not have access to _sendPromise to catch errors
          // downstream from streamPromise, so they should not throw.
          console.error(e);
        }
      });
    return streamPromise;
  }
}
