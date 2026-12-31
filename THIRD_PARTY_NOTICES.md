# Third-party notices

## MediaPipe models

`face_landmarker.task` and `hand_landmarker.task`, which `scripts/fetch-models.sh` downloads, are published by Google under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). Lookpoint also uses the MediaPipe and LiteRT libraries, under the same license.

## BlazeGaze (WebEyeTrack)

`src/lookpoint/assets/blazegaze.tflite` was converted to 16-bit LiteRT from the weights in [RedForestAI/WebEyeTrack](https://github.com/RedForestAI/WebEyeTrack). `EyeNet` in `src/lookpoint/tracking.py` follows its preprocessing.

The weights were trained on MPIIFaceGaze, a dataset released for non-commercial use (CC BY-NC-SA 4.0). Check whether that matters for you before using the model commercially.

> Copyright (c) 2025 (Eduardo Davalos, Yike Zhang, Amanda Goodwin, Gautam Biswas)
>
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
