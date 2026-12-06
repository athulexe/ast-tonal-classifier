# AST Narrowband Tonal Classifier

Audio Spectrogram Transformer (`MIT/ast-finetuned-audioset-10-10-0.4593`) fine-tuned on synthetic narrowband acoustic signals and exported to ONNX.

## Verified Scope & Experiments
- **Dataset:** 315 synthetic 4-second 16 kHz mono WAVs across 7 classes (6 discrete tonal frequencies + ambient Gaussian noise, 0–40 dB SNR)
- **Preprocessing:** 128-bin log-mel spectrograms (`25 ms` window, `10 ms` hop)
- **Evaluation:** Out-of-distribution SNR sweep down to -10 dB, frequency drift robustness up to +40 Hz vs. a 512-point FFT baseline, and `[CLS]` attention visualization
- **Deployment:** Validated static ONNX export via `onnxruntime`
