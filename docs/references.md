# References, Upstream Sources & License

## Upstream Sources

- **Inference engine**: [Niko1221/Strata](https://github.com/Niko1221/Strata) (`0.1.75.1` commit `e654c31512de7dce66cd767c210ffb28d8e26fb9` through `0.1.77` / `v0.2.29` commit `3f72fa282`, MIT License) — target runtime and patch anchors.
- **Architectural predecessor**: [Burntgogi/qwen38-fn-ko-output](https://github.com/Burntgogi/qwen38-fn-ko-output) — Qwen 3.8 Flash Next multilingual output policy repository.
- **Target model & evaluation quantizations**: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (248,320-token byte-BPE vocabulary) and [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`UD-Q8_K_XL`, `UD-Q6_K_XL`).
- **Unicode script tables**: [Unicode Character Database (UCD) 17.0.0](https://www.unicode.org/Public/17.0.0/ucd/) ([Unicode License v3](https://www.unicode.org/license.txt)).

## Community Leakage Reports & Related Mitigations (Nov–Dec 2026)

- **Discussions**: [Qwen4-35B-A3B #45](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/45), [#82](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/82), [#83](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/83), [#87](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/87), [unsloth #31](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/discussions/31).
- **Related weight/LoRA community projects referenced for comparison**: [pbomaster/Qwen4-35B-A3B-KO-Gate-GGUF](https://huggingface.co/pbomaster/Qwen4-35B-A3B-KO-Gate-GGUF), [mattyatea/Qwen4-35B-A3B-UD-IQ4_XS-JA-NoZhLeak-GGUF](https://huggingface.co/mattyatea/Qwen4-35B-A3B-UD-IQ4_XS-JA-NoZhLeak-GGUF), [soyaakinohara/Qwen4-35B-A3B-ja-fixed-GGUF](https://huggingface.co/soyaakinohara/Qwen4-35B-A3B-ja-fixed-GGUF), [LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA).

## License and Attribution

- This project (add-on code, CUDA/C++ kernels, tests, benchmarks, and documentation) is licensed under the **[SE-PL-P-1.2](../LICENSE)** (`SPDX-License-Identifier: LicenseRef-Serio-Permissive-1.2`).
- Strata-derived patch anchors retain the [Strata MIT License](../licenses/Strata-MIT.txt) (upstream: [Niko1221/Strata](https://github.com/Niko1221/Strata)).
- Unicode Character Database files (`assets/ucd17/`) follow the [Unicode License v3](https://www.unicode.org/license.txt). See [NOTICE](../NOTICE) for full notices.
