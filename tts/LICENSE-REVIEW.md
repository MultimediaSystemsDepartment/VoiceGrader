# VoiceGrader — TTS Module Licensing

The original VoiceGrader source code is licensed under Apache-2.0. That
license does not relicense third-party software, model weights, datasets, or
private reference recordings. See the root
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) for the third-party
component table and commercial-use considerations.

## Third-party model repositories

| Component | Repository |
|---|---|
| OmniVoice | https://huggingface.co/k2-fsa/OmniVoice |
| XTTS v2 | https://huggingface.co/coqui/XTTS-v2 |
| Chatterbox | https://huggingface.co/ResembleAI/chatterbox |
| Piper Polish voice | https://huggingface.co/rhasspy/piper-voices/tree/main/pl/pl_PL/gosia/medium |

Model weights are not included. Operators must review the applicable terms
before downloading or using third-party models. In particular, XTTS-v2 is
licensed under the Coqui Public Model License 1.0.0, which permits only
non-commercial use of the model and its outputs. XTTS license acceptance
requires an explicit operator decision; the distribution does not generate
the acceptance file.

Private reference recordings are not distributed. Operators must provide
recordings they are authorized to use. Third-party license requirements apply
independently of the VoiceGrader source license.
