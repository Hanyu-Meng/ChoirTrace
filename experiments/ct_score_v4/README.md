# CT-Score v4 · Joint objective prototype

**Five synthetic tests passed.** Full joint training on recordings awaits verified audio-to-score timing. This directory provides the loss and masking logic. It contains no trained decoder or notation results.

The proposed model shares a mixture representation across performed MIDI and notation. The same four parts can sing with small timing differences while sharing bar lines. We aim to keep these differences in the note output and align notation to the common grid.

| Task | Target and loss |
|---|---|
| midi | Voice-labeled event tokens, cross-entropy |
| meter | One of six time signatures, cross-entropy |
| beat, downbeat | Frame probabilities, binary cross-entropy with logits |
| score | Notation tokens for complete aligned bars, cross-entropy |
| residual | Independently verified vocal onset minus shared grid time in seconds, Huber loss with 50 ms transition |

Each task uses a boolean validity mask. The beat, downbeat, score and residual terms also require explicit alignment masks. Invalid entries are removed before loss computation. Each active task contributes its mean loss to a weighted mean. With no valid objectives, skip both backward and optimizer updates.

```python
optimizer.zero_grad(set_to_none=True)
report = joint_loss(predictions, targets, valid, aligned)
if report.total is not None:
    report.total.backward()
    optimizer.step()
```

Use `python -I -B -m unittest discover -s experiments/ct_score_v4` from the repository root. The fixtures include a shared projection, two optimizer steps, invalid labels and missing timing evidence. These tests check gradients and masks. They cannot establish the quality of any underlying alignment.
