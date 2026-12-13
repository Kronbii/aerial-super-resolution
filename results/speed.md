# Enhancement speed, NVIDIA GeForce RTX 5050 Laptop GPU

Per frame: upload, network, resize to the scale, download. Median of 50 frames.

| Model | Precision | Scale | Input | Output | ms per frame | Frames per second |
|:---|:---|---:|:---|:---|---:|---:|
| imdn_p2 | fp16 | x2 | 640x360 | 1280x720 | 54.5 | 18.4 |
| imdn_p2 | fp16 | x2 | 960x540 | 1920x1080 | 136.1 | 7.3 |
| imdn_p2 | fp16 | x2 | 1280x720 | 2560x1440 | 244.0 | 4.1 |
| imdn_p2 | fp16 | x4 | 640x360 | 2560x1440 | 57.2 | 17.5 |
| imdn_p2 | fp16 | x4 | 960x540 | 3840x2160 | 138.6 | 7.2 |
| imdn_p2 | fp16 | x4 | 1280x720 | 5120x2880 | 269.3 | 3.7 |
| imdn_p2 | fp32 | x2 | 640x360 | 1280x720 | 124.5 | 8.0 |
| imdn_p2 | fp32 | x2 | 960x540 | 1920x1080 | 277.1 | 3.6 |
| imdn_p2 | fp32 | x2 | 1280x720 | 2560x1440 | 493.4 | 2.0 |
| imdn_p2 | fp32 | x4 | 640x360 | 2560x1440 | 124.5 | 8.0 |
| imdn_p2 | fp32 | x4 | 960x540 | 3840x2160 | 278.2 | 3.6 |
| imdn_p2 | fp32 | x4 | 1280x720 | 5120x2880 | 522.9 | 1.9 |
| hat_p2 | fp16 | x2 | 640x360 | 1280x720 | 8502.7 | 0.1 |
| hat_p2 | fp16 | x4 | 640x360 | 2560x1440 | 8519.5 | 0.1 |
