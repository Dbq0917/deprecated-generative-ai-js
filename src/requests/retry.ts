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

import { RetryOptions } from "../../types";
import {
  GoogleGenerativeAIAbortError,
  GoogleGenerativeAIError,
  GoogleGenerativeAIFetchError,
  GoogleGenerativeAIRequestInputError,
} from "../errors";

/**
 * HTTP statuses that represent transient failures worth retrying.
 * Explicit client rejections (400/401/403/404, ...) are intentionally
 * absent: the server has rejected the request and retrying unchanged
 * would only repeat the same failure.
 */
export const DEFAULT_RETRYABLE_STATUS_CODES: number[] = [
  408, 429, 500, 502, 503, 504,
];

export const DEFAULT_RETRY_BASE_DELAY_MS = 200;
export const DEFAULT_RETRY_MAX_DELAY_MS = 8000;
export const DEFAULT_RETRY_MAX_RETRIES = 2;

/**
 * Normalized retry policy.
 * @internal
 */
export interface ResolvedRetryOptions {
  maxRetries: number;
  baseDelayMs: number;
  maxDelayMs: number;
  retryableStatusCodes: number[];
  jitter: boolean;
  shouldRetry?: (error: unknown, attempt: number) => boolean;
  sleep: (delayMs: number) => Promise<void>;
}

const defaultSleep = (delayMs: number): Promise<void> =>
  new Promise((resolve) => {
    setTimeout(resolve, delayMs);
  });

/**
 * Normalizes the user-provided retry configuration. Returns `undefined`
 * when retries are disabled (the default, or `maxRetries` <= 0).
 * @internal
 */
export function resolveRetryOptions(
  options?: RetryOptions | boolean,
): ResolvedRetryOptions | undefined {
  if (!options) {
    return undefined;
  }
  const config: RetryOptions =
    options === true ? { maxRetries: DEFAULT_RETRY_MAX_RETRIES } : options;
  // A config object only enables retries when it explicitly sets a
  // positive maxRetries; the `true` shortcut gets the default policy.
  const maxRetries = config.maxRetries ?? 0;
  if (maxRetries <= 0) {
    return undefined;
  }
  return {
    maxRetries,
    baseDelayMs: config.baseDelayMs ?? DEFAULT_RETRY_BASE_DELAY_MS,
    maxDelayMs: config.maxDelayMs ?? DEFAULT_RETRY_MAX_DELAY_MS,
    retryableStatusCodes: config.retryableStatusCodes ?? [
      ...DEFAULT_RETRYABLE_STATUS_CODES,
    ],
    jitter: config.jitter ?? true,
    shouldRetry: config.shouldRetry,
    sleep: config.sleep ?? defaultSleep,
  };
}

/**
 * Classifies an error as retryable under the resolved policy.
 * @internal
 */
export function isRetryableError(
  error: unknown,
  options: ResolvedRetryOptions,
): boolean {
  if (error instanceof GoogleGenerativeAIRequestInputError) {
    return false;
  }
  if (error instanceof GoogleGenerativeAIFetchError) {
    return (
      error.status !== undefined &&
      options.retryableStatusCodes.includes(error.status)
    );
  }
  if (error instanceof GoogleGenerativeAIAbortError) {
    // Timeouts and fetch aborts are transient per-attempt failures.
    // User-initiated cancellation is filtered by the caller before this.
    return true;
  }
  if (error instanceof GoogleGenerativeAIError) {
    // Wrapped fetch/network failures (e.g. connection reset, DNS).
    return true;
  }
  if (error instanceof Error) {
    return true;
  }
  return false;
}

/**
 * Computes the backoff delay before the retry following `attempt`
 * (0-based failed attempt index). With jitter enabled the delay is a
 * random value in `[0, exponentialBackoff]` (full jitter).
 * @internal
 */
export function getRetryDelayMs(
  attempt: number,
  options: ResolvedRetryOptions,
): number {
  const exponential = Math.min(
    options.maxDelayMs,
    options.baseDelayMs * 2 ** attempt,
  );
  if (!options.jitter) {
    return exponential;
  }
  return Math.floor(Math.random() * (exponential + 1));
}

/**
 * Runs `operation` with exponential-backoff retries. Each invocation of
 * `operation` is an independent attempt and is responsible for building
 * its own request/timeout, so a timeout on one attempt never cancels the
 * others.
 *
 * @param operation - receives the 0-based attempt index.
 * @param options - retry configuration; falsy/disabled runs once.
 * @param classify - optional override for whether a failed attempt may be
 * retried; receives the error and the 1-based failed attempt number.
 * @internal
 */
export async function withRetry<T>(
  operation: (attempt: number) => Promise<T>,
  options?: RetryOptions | boolean,
  classify?: (error: unknown, attempt: number) => boolean,
): Promise<T> {
  const resolved = resolveRetryOptions(options);
  if (!resolved) {
    return operation(0);
  }

  let lastError: unknown;
  for (let attempt = 0; attempt <= resolved.maxRetries; attempt += 1) {
    try {
      return await operation(attempt);
    } catch (error) {
      lastError = error;
      const attemptNumber = attempt + 1;
      const hasRetriesLeft = attempt < resolved.maxRetries;
      const shouldRetry = classify
        ? classify(error, attemptNumber)
        : resolved.shouldRetry
        ? resolved.shouldRetry(error, attemptNumber)
        : isRetryableError(error, resolved);
      if (!hasRetriesLeft || !shouldRetry) {
        throw error;
      }
      const delayMs = getRetryDelayMs(attempt, resolved);
      await resolved.sleep(delayMs);
    }
  }
  throw lastError;
}
