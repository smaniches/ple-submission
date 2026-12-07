# Copyright 2026 Santiago Maniches
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Entrypoint: serve `harness.solve` over the PLE serve protocol on `$PORT`.

The wire protocol (task / exec / read_file / write_file / http / log / usage /
done / error) is implemented by `taskbridge.py` (vendored from the official PLE
starter kit, Apache-2.0). The agent loop lives in `harness.py`.
"""

import harness
import taskbridge

if __name__ == "__main__":
  taskbridge.run(harness.solve)
