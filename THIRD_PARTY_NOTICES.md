# VoiceGrader Third-Party Notices

Except where otherwise indicated, the original VoiceGrader source code in
this repository is licensed under the Apache License, Version 2.0. See the
root LICENSE file for the complete license text.

The Apache-2.0 license does not apply to third-party software, model weights,
datasets, container images, or other external assets used with VoiceGrader.
Those materials remain subject to their respective licenses. Model weights
and private reference recordings are not distributed in this repository.

## Key third-party components

This table covers the external components with material deployment or
commercial-use implications. It is not a software bill of materials and does
not replace the license notices shipped with direct or transitive
dependencies.

| Component | How VoiceGrader uses it | Upstream license or terms | Practical implication |
| --- | --- | --- | --- |
| Coqui TTS 0.22.0 | Installed when the optional XTTS engine image is built | Mozilla Public License 2.0: https://github.com/coqui-ai/TTS/blob/v0.22.0/LICENSE.txt | MPL-2.0 obligations apply to the Coqui TTS software independently of VoiceGrader's Apache-2.0 license. |
| XTTS-v2 model weights | Downloaded separately by the operator; not distributed here | Coqui Public Model License 1.0.0: https://huggingface.co/coqui/XTTS-v2/blob/main/LICENSE.txt | The license permits only non-commercial use of the model and its outputs. Commercial deployment requires separate permission or a different appropriately licensed model. |
| Piper (`piper-tts`) | Installed when the Piper engine image is built | GNU General Public License 3.0 or later: https://github.com/OHF-Voice/piper1-gpl/blob/main/COPYING | GPL obligations apply when the Piper software is copied, modified, or distributed. Confirm the exact installed package version because the dependency is not pinned. |
| Piper `pl_PL-gosia-medium` voice | Downloaded separately by the operator; not distributed here | MIT repository license; source dataset identified as CC0: https://huggingface.co/rhasspy/piper-voices/tree/main/pl/pl_PL/gosia/medium | The voice model and its source dataset have terms separate from the Piper engine. Review the model card and repository metadata before redistribution. |
| Chatterbox 0.1.7 and Chatterbox model weights | Installed or downloaded for the optional Chatterbox engine | MIT License: https://pypi.org/project/chatterbox-tts/0.1.7/ and https://huggingface.co/ResembleAI/chatterbox | Preserve the upstream copyright and license notice when redistributing the software or model. |
| OmniVoice 0.2.0 and OmniVoice model weights | Installed or downloaded for the optional OmniVoice engine | Apache License 2.0: https://github.com/k2-fsa/OmniVoice/blob/main/LICENSE | OmniVoice remains separately licensed even though its license is also Apache-2.0. |
| n8n | Optional external automation platform for the included workflow definitions; n8n itself is not distributed here | Sustainable Use License, with separately licensed enterprise portions: https://github.com/n8n-io/n8n/blob/master/LICENSE.md | The Sustainable Use License is a fair-code license, not an OSI-approved open-source license. It allows specified internal-business and non-commercial uses but restricts other commercial use and distribution. |

## Commercial use

The Apache-2.0 license for VoiceGrader's original code does not by itself
authorize commercial use of the complete deployment. In particular, the
XTTS-v2 model license restricts the model and its outputs to non-commercial
use, and n8n has use and distribution restrictions. Anyone deploying
VoiceGrader in a hospital, law office, or other commercial or institutional
setting must review the licenses of the exact components and model versions
they select and obtain any additional permissions required for that use.

This notice is provided for transparency and is not legal advice.
