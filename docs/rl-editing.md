# Reinforcement learning for editing

A strategy for teaching genera to edit images, 3D models and scenes from what
the user asks, once stages 4 and 5 of the [roadmap](../ROADMAP.md) give it a
supervised base to start from. It applies to the planned unified model, a
mixture of transformers that takes in images, text and renders and generates
from them.

## The idea

Supervised pairs teach the model what an edit looks like. RL teaches it to make
the edit the user asked for: it tries an edit several times, each attempt is
scored, and the weights move toward the attempts that scored above the group's
average. The same backprop as pretraining changes the weights; only the signal
differs.

Three things decide whether this works, in this order: a base model that
already succeeds some of the time, rewards that can't be gamed, and credit that
lands on the part of the output that was wrong.

## The loop

1. **Task.** A source (image, render or scene) and an instruction.
2. **Sample.** A group of attempts per task, 8 to 16.
3. **Apply and render.** Mira applies each edit and renders it from a few fixed
   cameras, headless. Rendering is in the inner loop, so measure edits rendered
   per second before scaling anything else.
4. **Score.** Rewards below, combined into one number per attempt, plus a
   written critique.
5. **Advantage.** Each attempt's reward minus the group mean, divided by the
   group's standard deviation (GRPO).
6. **Update.** Raise the probability of above-average attempts, lower the
   others, with clipping and a KL penalty to the supervised model so it doesn't
   drift toward whatever fools the reward.

A group where every attempt scores the same carries no signal. Keep tasks where
the model succeeds roughly 20 to 60% of the time, and make them harder as it
improves (a curriculum).

## Two kinds of output

**Generated pixels or latents** (stages 4 and 5 as planned). A flow model's
sampler is deterministic, so it has no probability to raise or lower. Flow-GRPO
and DanceGRPO solve this by sampling with an SDE that has the same marginals as
the ODE, so each step is a Gaussian with a log-probability. That log-probability
is a sum over pixels or latent patches, which matters for critiques below.

**Edit operations** (for 3D and scenes). The model writes the edit as a short
program against a scene API in Meadow: extrude, bevel, move a bone, set a
material. That keeps the action space small, every edit inspectable and
undoable, and the output tokens instead of vertices. This needs the model to
generate text or code, which the unified model is meant to do.

Use edit operations for 3D and scene edits wherever an operation exists, and
generation for what they can't express (new geometry from nothing, textures,
photographic changes).

## Rewards

Checkable signals carry most of the weight; judgment fills in what can't be
checked.

- **Validity.** The program runs; the mesh stays clean (normals, manifold where
  required, no degenerate faces). Free and reliable.
- **Target match.** For tasks made from a known before and after, geometric
  distance (Chamfer) between meshes, and similarity between renders from the
  fixed cameras.
- **Preservation.** Regions the instruction didn't mention should not change.
  Measure the change outside the edited region.
- **Instruction following.** A vision model judges whether the render matches
  the instruction. It is the easiest to game, so it never carries the reward
  alone.

Synthetic tasks come cheap: apply random operations to an existing asset,
record them, and ask the model to recover the edit from a description of it.

## Critiques instead of a single score

One score for a whole attempt is blunt: every part of it gets the same credit.
The vision judge also writes a critique ("the left armrest is too thin") and
the critique decides where the credit goes. This follows Text2Grad (Microsoft,
ICLR 2026), which aligns each phrase of a critique with the tokens it is about
and turns those into span-level rewards.

- **Edit operations:** map each critique phrase to the operations that touched
  that part (by object, face or bone ids). Those operations get its penalty;
  the rest of the edit keeps the attempt's overall advantage.
- **Generated pixels or latents:** the judge grounds each phrase to a mask on
  the image. Because the step log-probability is a sum over patches, each
  patch's term can take its own advantage: the overall advantage, adjusted
  inside the masks the critique points at.

Backprop then finds the weights that produced those parts. There is no need to
route anything to particular neurons, since what the model knows is spread
across them.

Two related methods use the critique differently and can be added later:

- **Critique-GRPO** trains on the first attempt and on a second attempt made
  after reading the critique. Models that have plateaued on scores alone can
  often fix an edit once told what is wrong.
- **Self-distillation** (Song et al., ICML 2026, RL from text feedback): train
  the model to produce, on its first try, what it produced after reading the
  critique, so it doesn't need critiques when a user is editing.

## Order of work

1. Supervised editing first (roadmap stage 4): inpainting, instruction pairs,
   and for 3D, recorded random operations. RL from scratch gets nothing to
   reinforce.
2. RL on checkable tasks: validity, target match and preservation only.
3. Add the vision judge and its critiques, with critique-level credit.
4. Multi-step editing: the model looks at its render, notices what is wrong and
   fixes it, rewarded at the end. This is the part aimed at responding to user
   input.

## Risks

- **Reward hacking.** Watch samples, not just reward curves. Keep the KL
  penalty, and check the judge against held-out human ratings now and then.
- **Narrow transfer.** Edits learned on one kind of asset may not carry to
  another. Mix asset categories in every batch.
- **Cost.** Every step samples and renders a group. A fast headless render path
  in Mira matters as much as the model.
