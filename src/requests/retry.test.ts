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
import { restore, stub } from "sinon";
import * as sinonChai from "sinon-chai";
import * as chaiAsPromised from "chai-as-promised";
import { Task, makeModelRequest } from "./request";
import { withRetry } from "./retry";
import {
  GoogleGenerativeAIAbortError,
  GoogleGenerativeAIError,
  GoogleGenerativeAIFetchError,
  GoogleGenerativeAIRequestInputError,
} from "../errors";

use(sinonChai);
use(chaiAsPromised);

const noopSleep = async (): Promise<void> => {};

describe("retry", () => {
  afterEach(() => {
    restore();
  });

  describe("withRetry", () => {
    it("runs the operation once when retry is not configured", async () => {
      const operation = stub().resolves("ok");
      expect(await withRetry(operation, undefined)).to.equal("ok");
      expect(operation).to.be.calledOnce;
    });

    it("retries transient failures with exponential backoff and succeeds", async () => {
      const delays: number[] = [];
      const operation = stub();
      operation
        .onFirstCall()
        .rejects(new GoogleGenerativeAIError("network blip"))
        .onSecondCall()
        .rejects(new GoogleGenerativeAIFetchError("rate limited", 429))
        .onThirdCall()
        .resolves("done");

      const result = await withRetry(operation, {
        maxRetries: 2,
        baseDelayMs: 200,
        jitter: false,
        sleep: async (ms) => {
          delays.push(ms);
        },
      });

      expect(result).to.equal("done");
      expect(operation).to.have.callCount(3);
      expect(delays).to.deep.equal([200, 400]);
    });

    it("throws the last error after exhausting retries", async () => {
      const operation = stub().rejects(
        new GoogleGenerativeAIFetchError("server error", 503),
      );
      await expect(
        withRetry(operation, {
          maxRetries: 2,
          baseDelayMs: 1,
          jitter: false,
          sleep: noopSleep,
        }),
      ).to.be.rejectedWith(GoogleGenerativeAIFetchError);
      expect(operation).to.have.callCount(3);
    });

    it("does not retry explicit client rejections (400/401/403/404)", async () => {
      for (const status of [400, 401, 403, 404]) {
        const operation = stub().rejects(
          new GoogleGenerativeAIFetchError(`rejected ${status}`, status),
        );
        await expect(
          withRetry(operation, {
            maxRetries: 3,
            baseDelayMs: 1,
            jitter: false,
            sleep: noopSleep,
          }),
        ).to.be.rejectedWith(GoogleGenerativeAIFetchError);
        expect(operation, `status ${status}`).to.be.calledOnce;
      }
    });

    it("does not retry request input errors", async () => {
      const operation = stub().rejects(
        new GoogleGenerativeAIRequestInputError("bad header"),
      );
      await expect(
        withRetry(operation, {
          maxRetries: 3,
          baseDelayMs: 1,
          sleep: noopSleep,
        }),
      ).to.be.rejectedWith(GoogleGenerativeAIRequestInputError);
      expect(operation).to.be.calledOnce;
    });

    it("respects a custom shouldRetry classifier", async () => {
      const operation = stub().rejects(
        new GoogleGenerativeAIFetchError("server error", 500),
      );
      await expect(
        withRetry(operation, {
          maxRetries: 3,
          baseDelayMs: 1,
          sleep: noopSleep,
          shouldRetry: () => false,
        }),
      ).to.be.rejectedWith(GoogleGenerativeAIFetchError);
      expect(operation).to.be.calledOnce;
    });
  });

  describe("makeModelRequest retry wiring", () => {
    const errorResponse = (status: number, statusText: string): Response =>
      ({
        ok: false,
        status,
        statusText,
        json: () =>
          Promise.resolve({ error: { message: `${status} ${statusText}` } }),
      }) as unknown as Response;

    it("retries retryable HTTP failures per configuration and then succeeds", async () => {
      const fetchStub = stub();
      fetchStub
        .onFirstCall()
        .resolves(errorResponse(503, "Service Unavailable"))
        .onSecondCall()
        .resolves(errorResponse(429, "Too Many Requests"))
        .onThirdCall()
        .resolves({ ok: true } as Response);

      const response = await makeModelRequest(
        "models/model-name",
        Task.GENERATE_CONTENT,
        "key",
        false,
        "{}",
        {
          retry: {
            maxRetries: 2,
            baseDelayMs: 1,
            jitter: false,
            sleep: noopSleep,
          },
        },
        fetchStub as typeof fetch,
      );

      expect(response.ok).to.be.true;
      expect(fetchStub).to.have.callCount(3);
    });

    it("does not retry a 400 explicit rejection", async () => {
      const fetchStub = stub().resolves(errorResponse(400, "Bad Request"));
      await expect(
        makeModelRequest(
          "models/model-name",
          Task.GENERATE_CONTENT,
          "key",
          false,
          "{}",
          {
            retry: { maxRetries: 3, baseDelayMs: 1, sleep: noopSleep },
          },
          fetchStub as typeof fetch,
        ),
      ).to.be.rejectedWith(GoogleGenerativeAIFetchError);
      expect(fetchStub).to.be.calledOnce;
    });

    it("enables the default policy when retry is true", async () => {
      const fetchStub = stub();
      fetchStub
        .onFirstCall()
        .resolves(errorResponse(500, "Internal Server Error"))
        .onSecondCall()
        .resolves({ ok: true } as Response);

      const response = await makeModelRequest(
        "models/model-name",
        Task.GENERATE_CONTENT,
        "key",
        false,
        "{}",
        { retry: true },
        fetchStub as typeof fetch,
      );

      expect(response.ok).to.be.true;
      expect(fetchStub).to.have.callCount(2);
    });

    it("gives every attempt its own abort signal and timeout", async () => {
      const fetchStub = stub();
      fetchStub
        .onFirstCall()
        .rejects(new DOMException("Request aborted.", "AbortError"))
        .onSecondCall()
        .resolves({ ok: true } as Response);

      const response = await makeModelRequest(
        "models/model-name",
        Task.GENERATE_CONTENT,
        "key",
        false,
        "{}",
        {
          timeout: 1000,
          retry: {
            maxRetries: 1,
            baseDelayMs: 1,
            jitter: false,
            sleep: noopSleep,
          },
        },
        fetchStub as typeof fetch,
      );

      expect(response.ok).to.be.true;
      expect(fetchStub).to.have.callCount(2);
      const firstSignal = (fetchStub.firstCall.args[1] as RequestInit)
        .signal as AbortSignal;
      const secondSignal = (fetchStub.secondCall.args[1] as RequestInit)
        .signal as AbortSignal;
      expect(firstSignal).to.not.equal(secondSignal);
      expect(firstSignal.aborted).to.equal(false);
      expect(secondSignal.aborted).to.equal(false);
    });

    it("a timeout on one attempt does not cancel the next attempt", async () => {
      const fetchStub = stub();
      fetchStub
        .onFirstCall()
        .callsFake((_url: string, options: RequestInit) => {
          const signal = options.signal as AbortSignal;
          return new Promise<Response>((_resolve, reject) => {
            signal.addEventListener("abort", () => {
              reject(
                new DOMException(
                  "The operation was aborted due to timeout",
                  "AbortError",
                ),
              );
            });
          });
        });
      fetchStub.onSecondCall().resolves({ ok: true } as Response);

      const response = await makeModelRequest(
        "models/model-name",
        Task.GENERATE_CONTENT,
        "key",
        false,
        "{}",
        {
          timeout: 25,
          retry: {
            maxRetries: 1,
            baseDelayMs: 1,
            jitter: false,
            sleep: noopSleep,
          },
        },
        fetchStub as typeof fetch,
      );

      expect(response.ok).to.be.true;
      expect(fetchStub).to.have.callCount(2);
      const secondSignal = (fetchStub.secondCall.args[1] as RequestInit)
        .signal as AbortSignal;
      expect(secondSignal.aborted).to.equal(false);
    });

    it("stops retrying when the caller aborts the request signal", async () => {
      const userController = new AbortController();
      const fetchStub = stub().callsFake(
        (_url: string, _options: RequestInit) => {
          userController.abort();
          return Promise.reject(new DOMException("Aborted", "AbortError"));
        },
      );

      await expect(
        makeModelRequest(
          "models/model-name",
          Task.GENERATE_CONTENT,
          "key",
          false,
          "{}",
          {
            signal: userController.signal,
            timeout: 5000,
            retry: { maxRetries: 3, baseDelayMs: 1, sleep: noopSleep },
          },
          fetchStub as typeof fetch,
        ),
      ).to.be.rejectedWith(GoogleGenerativeAIAbortError);
      expect(fetchStub).to.be.calledOnce;
    });
  });
});
