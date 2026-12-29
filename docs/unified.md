# Shared dialogue and retrieval model

[Unified](../loops/unified.py) uses one Situation and Exchange core for
adaptive dialogue tracking and two-round question-conditioned retrieval.
Load a trusted unified checkpoint with its own field schema, lexical
weights, rule bank and learned reader projections. Weights are distributed
separately. Create a fresh session per conversation.

```python
from loops.unified import Unified

model = Unified.load("unified.pt")
session = model.session(capacity=128)
first = session.append("user", "I want a hotel in the west.")
reply = "What price range?"
prediction = session.forecast(reply)
latest = session.append("user", "Cheap, in the north.", previous=reply)
evidence = session.search("Which area was discussed?")
```

Pass each user message once with its previous system reply. For meeting
retrieval append individual speaker turns without a previous reply. The
first element of each search result is the zero-based turn index. The
second is a list of predicted dialogue field IDs at that time. The
dialogue schema is domain specific. These IDs do not label meeting topics.

The session keeps current facts and at most 128 episodes by default.
Capacity limits turn count, not bytes. A search reads retained episodes
in chronological order with fresh recurrent state. It does not update
current facts or use the snapshots as ranking features. The neural reader
selects the first result and lexical overlap supplies up to four more.

Optional forecasting predicts a single word in the next user message.
Call it once after a system reply. The next append updates the session's
evidence for all triggered rules, including suspended ones. A prediction
can be absent. Forecasts do not change the dialogue or retrieval scores.
Saving the model preserves initial rule statistics, not active conversations
or session-specific updates.

To fit a reader, construct `Unified(stream, idf, unknown)` with a consolidated
Stream, training IDF dictionary and unknown-word weight. The constructor
freezes the supplied stream in place. Train the two projections using
`model(features)` on batches of retained turns with eight features from
[MeetingMemory](../baseline/retrieval.py). Use `model.eval()` after fitting.

## Optional value ranking

For a consolidated stream, load the matching trained ranker separately
after moving the model to its inference device.

```python
import torch
from baseline.value_ranker import ValueRanker

ranker = ValueRanker(model.stream)
ranker.load_state_dict(torch.load("ranker.pt", weights_only=True, map_location="cpu"))
session = model.session(ranker=ranker.eval())
```

The ranker can change which nonempty value wins. It preserves the empty
class score, the best nonempty score and the recurrent state. Session
snapshots include the ranked predictions. For a single turn use
`stream.step(tokens, state, adaptive=True, ranker=ranker)`.
The model checkpoint excludes the ranker. Its parameter shapes alone
cannot establish that it was fitted for a particular model.
