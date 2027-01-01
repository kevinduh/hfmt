## General goals
Create a training path for encoder-decoder (seq2seq) models, alongside SFT, CPT and RL. Start with Marian models (as instantiated by OpusMT): https://huggingface.co/docs/transformers/en/model_doc/marian

Later, the same training script should also cover pretrained speech models (Whisper, SeamlessM4T), and we want cascades
(speech model -> transcript -> MT model). These are not part of this feature, but the design should leave room for them.

This should not interfere with the existing code paths: people running SFT, CPT, inference or RL keep running them as now.

I imagine the following use scenarios:
- Train a small MT model from scratch or pre-trained weights on our bitext, as a baseline for the LLM-based systems
- Decode test sets with the trained model, with scores that compare directly to those of SFT and RL runs

## Specific requirements

1. Training:
  Same features as SFT where they make sense: Hydra config, grids, resume, dev BLEU during training, early stopping, best
  checkpoint, W&B with metrics only. The training hyperparameters need their own defaults, since training from scratch
  is different from fine-tuning.

2. Inference:
  Decode a finished run into <run folder>/inf/<inf_name>/, with the same output files and scores as SFT.

3. Launching:
  Preferably `bash egs/launch.sh train_seq2seq <yaml>`. 

4. Room for speech models:
  The training script should not assume that the input is text. Keep what is specific to a model family (building the model,
  making batches, generation options) apart from the training loop. Don't write audio code or a general plugin system yet.

5. Existing code:
  hfmt/train_seq2seq.py and its recipes (Marian, T5) don't match the Transformers versions we use now. Replace them. We don't need T5

## Out of scope
- Speech models, audio data and cascades (later features)
- Multi-GPU training

## Additional assumptions
- Assume data is not too large (on the order of thousands to millions of sentences). Focus on one GPU and simple batching. 
- Use /exp/kduh/data/mt/tedtalks/multitarget/RAWTXT as initial trial. Create something like egs/tedtalks/de-en and use ted_train_en-de.{en,de}.sent in that folder as train. 

## Questions:
- Should we have a separate branch s2s_egs/ or can use use egs/ and share some of the code? Perhaps all the code path is similar to SFT/CPT branch?
