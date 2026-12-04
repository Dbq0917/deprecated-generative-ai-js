---
"@google/generative-ai": minor
---

Harden multi-turn chat sessions and request resilience:

- `ChatSession.getHistory()` (and the seeded `history` option) now return/store deep copies, so callers sorting or mutating history cannot change the context sent on later turns.
- Each Q&A round is committed to history as a whole only after the response or the full aggregated stream finishes; a broken/interrupted stream leaves no partial round, so resending the same question is not duplicated.
- Add whole-round history trimming helpers (`trimHistoryToRounds`, `trimHistoryToTokenLimit`, `trimChatHistory`, `groupHistoryIntoRounds`, `cloneChatHistory`) and `StartChatParams.historyMaxRounds` / `historyMaxTokens` to trim oldest complete rounds without splitting a question from its answer.
- Add configurable retry policy (`RequestOptions.retry` / `RetryOptions`) with exponential backoff and jitter, per-attempt timeout/abort signals (one attempt's timeout cannot cancel later attempts), and no retries for explicit non-retryable rejections such as 400/401/403/404 or request-input errors.
