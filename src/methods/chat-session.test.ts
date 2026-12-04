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

import { expect, use } from "chai";
import { match, restore, stub, useFakeTimers } from "sinon";
import * as sinonChai from "sinon-chai";
import * as chaiAsPromised from "chai-as-promised";
import * as generateContentMethods from "./generate-content";
import {
  Content,
  GenerateContentRequest,
  GenerateContentResult,
  GenerateContentStreamResult,
} from "../../types";
import { ChatSession } from "./chat-session";
import { getMockResponse } from "../../test-utils/mock-response";
import * as request from "../requests/request";

use(sinonChai);
use(chaiAsPromised);

describe("ChatSession", () => {
  afterEach(() => {
    restore();
  });
  describe("sendMessage()", () => {
    it("generateContent errors should be catchable", async () => {
      const generateContentStub = stub(
        generateContentMethods,
        "generateContent",
      ).rejects("generateContent failed");
      const chatSession = new ChatSession("MY_API_KEY", "a-model");
      await expect(chatSession.sendMessage("hello")).to.be.rejected;
      expect(generateContentStub).to.be.calledWith(
        "MY_API_KEY",
        "a-model",
        match.any,
      );
    });
    it("generateContent errors should not persist", async () => {
      const generateContentStub = stub(
        generateContentMethods,
        "generateContent",
      ).rejects("generateContent failed");
      const chatSession = new ChatSession("MY_API_KEY", "a-model");
      await expect(chatSession.sendMessage("hello")).to.be.rejected;
      expect(generateContentStub).to.be.calledWith(
        "MY_API_KEY",
        "a-model",
        match.any,
      );
      restore();

      // Subsequent call should succeed.
      const mockResponse = getMockResponse(
        "unary-success-basic-reply-short.json",
      );
      stub(request, "makeModelRequest").resolves(mockResponse as Response);
      await expect(chatSession.sendMessage("hello")).to.not.be.rejected;
    });
  });
  describe("sendMessageRecitationErrorNotAddingResponseToHistory()", () => {
    it("generateContent errors should be catchable", async () => {
      const mockResponse = getMockResponse("unary-failure-citations.json");
      stub(request, "makeModelRequest").resolves(mockResponse as Response);
      const chatSession = new ChatSession("MY_API_KEY", "a-model");
      await chatSession.sendMessage("hello");
      expect((await chatSession.getHistory()).length).equals(0);
    });
  });
  describe("sendMessageStream()", () => {
    it("generateContentStream errors should be catchable", async () => {
      const clock = useFakeTimers();
      const consoleStub = stub(console, "error");
      const generateContentStreamStub = stub(
        generateContentMethods,
        "generateContentStream",
      ).rejects("generateContentStream failed");
      const chatSession = new ChatSession("MY_API_KEY", "a-model");
      await expect(chatSession.sendMessageStream("hello")).to.be.rejected;
      expect(generateContentStreamStub).to.be.calledWith(
        "MY_API_KEY",
        "a-model",
        match.any,
      );
      await clock.runAllAsync();
      expect(consoleStub).to.not.be.called;
      clock.restore();
    });
    it("downstream sendPromise errors should log but not throw", async () => {
      const clock = useFakeTimers();
      const consoleStub = stub(console, "error");
      // make candidates error when read as an array
      const generateContentStreamStub = stub(
        generateContentMethods,
        "generateContentStream",
      ).resolves({ candidates: 3 } as unknown as GenerateContentStreamResult);
      const chatSession = new ChatSession("MY_API_KEY", "a-model");
      await chatSession.sendMessageStream("hello");
      expect(generateContentStreamStub).to.be.calledWith(
        "MY_API_KEY",
        "a-model",
        match.any,
      );
      await clock.runAllAsync();
      expect(consoleStub.args[0][0].toString()).to.include(
        "properties of undefined",
      );
      clock.restore();
    });
  });

  describe("history copies", () => {
    it("getHistory() returns a deep copy isolated from session state", async () => {
      const initialHistory: Content[] = [
        { role: "user", parts: [{ text: "hi" }] },
        { role: "model", parts: [{ text: "hello" }] },
      ];
      const chatSession = new ChatSession("MY_API_KEY", "a-model", {
        history: initialHistory,
      });

      // The page keeps its own reference to the seeded history and sorts
      // / mutates it before the first send.
      initialHistory.reverse();
      initialHistory.push({ role: "user", parts: [{ text: "external" }] });
      (initialHistory[0].parts[0] as { text: string }).text = "caller-mutated";

      const historyCopy = await chatSession.getHistory();
      expect(historyCopy).to.have.length(2);
      expect(historyCopy.map((content) => content.role)).to.deep.equal([
        "user",
        "model",
      ]);
      expect((historyCopy[0].parts[0] as { text: string }).text).to.equal("hi");

      // Sorting and mutating the returned copy must not flow back in.
      historyCopy.reverse();
      historyCopy.push({ role: "user", parts: [{ text: "sneaky" }] });
      (historyCopy[0].parts[0] as { text: string }).text = "copy-mutated";

      const freshHistory = await chatSession.getHistory();
      expect(freshHistory).to.have.length(2);
      expect(freshHistory.map((content) => content.role)).to.deep.equal([
        "user",
        "model",
      ]);
      expect((freshHistory[0].parts[0] as { text: string }).text).to.equal(
        "hi",
      );
      expect((freshHistory[1].parts[0] as { text: string }).text).to.equal(
        "hello",
      );
    });

    it("builds request contents from internal history after copy mutation", async () => {
      const generateContentStub = stub(
        generateContentMethods,
        "generateContent",
      ).resolves({
        response: {
          candidates: [{ content: { role: "model", parts: [{ text: "ok" }] } }],
        },
      } as unknown as GenerateContentResult);
      const initialHistory: Content[] = [
        { role: "user", parts: [{ text: "q1" }] },
        { role: "model", parts: [{ text: "a1" }] },
      ];
      const chatSession = new ChatSession("MY_API_KEY", "a-model", {
        history: initialHistory,
      });

      const returnedCopy = await chatSession.getHistory();
      returnedCopy.reverse();
      returnedCopy.sort((a, b) => b.role.localeCompare(a.role));

      await chatSession.sendMessage("q2");

      const requestArg = generateContentStub.firstCall
        .args[2] as GenerateContentRequest;
      expect(
        requestArg.contents.map(
          (content) => (content.parts[0] as { text: string }).text,
        ),
      ).to.deep.equal(["q1", "a1", "q2"]);
    });
  });

  describe("streaming round atomicity", () => {
    it("rolls back a broken stream and resending sends the question once", async () => {
      const consoleErrorStub = stub(console, "error");
      const partialChunk = JSON.stringify({
        candidates: [
          {
            content: { role: "model", parts: [{ text: "partial" }] },
            index: 0,
          },
        ],
      });
      let pullCount = 0;
      const brokenBody = new ReadableStream<Uint8Array>({
        pull(controller) {
          pullCount += 1;
          if (pullCount === 1) {
            controller.enqueue(
              new TextEncoder().encode(`data: ${partialChunk}\n\n`),
            );
          } else {
            controller.error(new Error("connection reset mid-stream"));
          }
        },
      });
      const makeRequestStub = stub(request, "makeModelRequest").resolves({
        ok: true,
        body: brokenBody,
      } as unknown as Response);

      const chatSession = new ChatSession("MY_API_KEY", "a-model");
      const streamResult = await chatSession.sendMessageStream("同一句问题");

      let streamError: unknown;
      try {
        for await (const _chunk of streamResult.stream) {
          // Consume the partial chunks until the connection breaks.
        }
      } catch (error) {
        streamError = error;
      }
      expect(streamError).to.exist;
      await streamResult.response.catch(() => {});

      const historyAfterBreak = await chatSession.getHistory();
      expect(historyAfterBreak).to.have.length(0);
      expect(consoleErrorStub.called).to.equal(true);

      const brokenRequestBody = JSON.parse(
        makeRequestStub.firstCall.args[4] as string,
      ) as GenerateContentRequest;
      expect(brokenRequestBody.contents).to.have.length(1);
      expect(
        (brokenRequestBody.contents[0].parts[0] as { text: string }).text,
      ).to.equal("同一句问题");

      // The user resends the same question after the break; the failed
      // round left no trace, so the question is not duplicated.
      makeRequestStub.resolves(
        getMockResponse("unary-success-basic-reply-short.json") as Response,
      );
      const result = await chatSession.sendMessage("同一句问题");
      expect(result.response.text()).to.equal("Helena");

      const resendRequestBody = JSON.parse(
        makeRequestStub.lastCall.args[4] as string,
      ) as GenerateContentRequest;
      const userTexts = resendRequestBody.contents
        .filter((content) => content.role === "user")
        .map((content) => (content.parts[0] as { text: string }).text);
      expect(userTexts).to.deep.equal(["同一句问题"]);
      expect(resendRequestBody.contents).to.have.length(1);

      const finalHistory = await chatSession.getHistory();
      expect(finalHistory.map((content) => content.role)).to.deep.equal([
        "user",
        "model",
      ]);
    });
  });

  describe("whole-round history trimming", () => {
    const threeRoundsHistory = (): Content[] => {
      const history: Content[] = [];
      for (let index = 1; index <= 3; index += 1) {
        history.push({ role: "user", parts: [{ text: `q${index}` }] });
        history.push({ role: "model", parts: [{ text: `a${index}` }] });
      }
      return history;
    };

    it("keeps only the newest configured rounds in the request", async () => {
      const generateContentStub = stub(
        generateContentMethods,
        "generateContent",
      ).resolves({
        response: {
          candidates: [{ content: { role: "model", parts: [{ text: "ok" }] } }],
        },
      } as unknown as GenerateContentResult);
      const chatSession = new ChatSession("MY_API_KEY", "a-model", {
        history: threeRoundsHistory(),
        historyMaxRounds: 2,
      });

      await chatSession.sendMessage("q4");

      const requestArg = generateContentStub.firstCall
        .args[2] as GenerateContentRequest;
      expect(
        requestArg.contents.map(
          (content) => (content.parts[0] as { text: string }).text,
        ),
      ).to.deep.equal(["q2", "a2", "q3", "a3", "q4"]);

      const internalHistory = await chatSession.getHistory();
      expect(internalHistory).to.have.length(8);
    });

    it("trims to a token budget by whole rounds from the oldest", async () => {
      const generateContentStub = stub(
        generateContentMethods,
        "generateContent",
      ).resolves({
        response: {
          candidates: [{ content: { role: "model", parts: [{ text: "ok" }] } }],
        },
      } as unknown as GenerateContentResult);
      const chatSession = new ChatSession("MY_API_KEY", "a-model", {
        history: threeRoundsHistory(),
        historyMaxTokens: 3,
      });

      await chatSession.sendMessage("q4");

      const requestArg = generateContentStub.firstCall
        .args[2] as GenerateContentRequest;
      expect(
        requestArg.contents.map(
          (content) => (content.parts[0] as { text: string }).text,
        ),
      ).to.deep.equal(["q3", "a3", "q4"]);
    });
  });

  describe("retry configuration", () => {
    it("passes model-level retry options through to fetch attempts", async () => {
      const successJson = JSON.stringify({
        candidates: [
          {
            content: { role: "model", parts: [{ text: "recovered" }] },
            index: 0,
          },
        ],
      });
      const fetchStub = stub(globalThis, "fetch");
      fetchStub
        .onFirstCall()
        .resolves(
          new Response(JSON.stringify({ error: { message: "busy" } }), {
            status: 503,
          }),
        )
        .onSecondCall()
        .resolves(
          new Response(successJson, {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );

      const chatSession = new ChatSession("MY_API_KEY", "a-model", undefined, {
        retry: {
          maxRetries: 1,
          baseDelayMs: 1,
          jitter: false,
          sleep: async () => {},
        },
      });

      const result = await chatSession.sendMessage("hello");
      expect(result.response.text()).to.equal("recovered");
      expect(fetchStub).to.have.callCount(2);
    });
  });
});
