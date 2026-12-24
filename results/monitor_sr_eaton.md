## eaton: 4,187 destroyed and 2,490 undamaged buildings; 118 images before, the first 3 after; red, green, blue and near infrared

| Order | Each building read over | AUC | Against 10 m images, read over 30 m (95% interval) | Against bicubic, read over the same | Against the better sharpened bicubic |
|:---|---:|---:|---:|---:|---:|
| Detect on the 10 m images | 10 m | 0.896 | -0.050 [-0.058, -0.042] |  |  |
| Detect on the 10 m images | 30 m | 0.946 | +0.000 [+0.000, +0.000] |  |  |
| Detect on the 10 m images, all ten bands | 10 m | 0.941 | -0.005 [-0.012, +0.001] |  |  |
| Detect on the 10 m images, all ten bands | 30 m | 0.956 | +0.010 [+0.004, +0.016] |  |  |
| Bicubic to 2.5 m, then detect (control) | 2.5 m | 0.909 | -0.038 [-0.046, -0.028] |  |  |
| Bicubic to 2.5 m, then detect (control) | 12.5 m | 0.930 | -0.016 [-0.022, -0.009] |  |  |
| Bicubic to 2.5 m, then detect (control) | 22.5 m | 0.946 | -0.000 [-0.004, +0.004] |  |  |
| Bicubic to 2.5 m, then detect (control) | 32.5 m | 0.954 | +0.008 [+0.005, +0.010] |  |  |
| Bicubic and mild sharpening to 2.5 m, then detect (control) | 2.5 m | 0.898 | -0.048 [-0.058, -0.038] |  |  |
| Bicubic and mild sharpening to 2.5 m, then detect (control) | 12.5 m | 0.927 | -0.020 [-0.027, -0.012] |  |  |
| Bicubic and mild sharpening to 2.5 m, then detect (control) | 22.5 m | 0.946 | -0.001 [-0.005, +0.004] |  |  |
| Bicubic and mild sharpening to 2.5 m, then detect (control) | 32.5 m | 0.954 | +0.008 [+0.005, +0.011] |  |  |
| Bicubic and strong sharpening to 2.5 m, then detect (control) | 2.5 m | 0.890 | -0.057 [-0.067, -0.045] |  |  |
| Bicubic and strong sharpening to 2.5 m, then detect (control) | 12.5 m | 0.925 | -0.022 [-0.029, -0.014] |  |  |
| Bicubic and strong sharpening to 2.5 m, then detect (control) | 22.5 m | 0.946 | -0.000 [-0.006, +0.005] |  |  |
| Bicubic and strong sharpening to 2.5 m, then detect (control) | 32.5 m | 0.955 | +0.008 [+0.005, +0.012] |  |  |
| SEN2SR to 2.5 m, then detect | 2.5 m | 0.898 | -0.049 [-0.058, -0.039] | -0.011 [-0.014, -0.008] | -0.000 [-0.003, +0.001] |
| SEN2SR to 2.5 m, then detect | 12.5 m | 0.928 | -0.018 [-0.025, -0.011] | -0.002 [-0.003, -0.000] | +0.002 [+0.000, +0.003] |
| SEN2SR to 2.5 m, then detect | 22.5 m | 0.946 | -0.001 [-0.005, +0.004] | -0.001 [-0.002, +0.000] | -0.000 [-0.002, +0.001] |
| SEN2SR to 2.5 m, then detect | 32.5 m | 0.952 | +0.006 [+0.003, +0.008] | -0.002 [-0.003, -0.001] | -0.003 [-0.004, -0.001] |
| Our IMDN to 2.5 m, then detect | 2.5 m | 0.924 | -0.022 [-0.032, -0.012] | +0.016 [+0.010, +0.021] | +0.026 [+0.020, +0.031] |
| Our IMDN to 2.5 m, then detect | 12.5 m | 0.946 | -0.000 [-0.009, +0.009] | +0.016 [+0.010, +0.022] | +0.019 [+0.014, +0.025] |
| Our IMDN to 2.5 m, then detect | 22.5 m | 0.960 | +0.014 [+0.006, +0.021] | +0.014 [+0.009, +0.019] | +0.014 [+0.010, +0.018] |
| Our IMDN to 2.5 m, then detect | 32.5 m | 0.965 | +0.018 [+0.012, +0.025] | +0.011 [+0.006, +0.015] | +0.010 [+0.006, +0.014] |
