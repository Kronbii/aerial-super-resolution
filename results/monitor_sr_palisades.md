## palisades: 1,822 destroyed and 1,450 undamaged buildings; 115 images before, the first 3 after; red, green, blue and near infrared

| Order | Each building read over | AUC | Against 10 m images, read over 30 m (95% interval) | Against bicubic, read over the same | Against the better sharpened bicubic |
|:---|---:|---:|---:|---:|---:|
| Detect on the 10 m images | 10 m | 0.933 | -0.035 [-0.042, -0.028] |  |  |
| Detect on the 10 m images | 30 m | 0.968 | +0.000 [+0.000, +0.000] |  |  |
| Detect on the 10 m images, all ten bands | 10 m | 0.959 | -0.008 [-0.014, -0.003] |  |  |
| Detect on the 10 m images, all ten bands | 30 m | 0.973 | +0.006 [+0.002, +0.009] |  |  |
| Bicubic to 2.5 m, then detect (control) | 2.5 m | 0.940 | -0.028 [-0.035, -0.022] |  |  |
| Bicubic to 2.5 m, then detect (control) | 12.5 m | 0.957 | -0.011 [-0.015, -0.005] |  |  |
| Bicubic to 2.5 m, then detect (control) | 22.5 m | 0.965 | -0.002 [-0.005, +0.002] |  |  |
| Bicubic to 2.5 m, then detect (control) | 32.5 m | 0.970 | +0.003 [-0.000, +0.005] |  |  |
| Bicubic and mild sharpening to 2.5 m, then detect (control) | 2.5 m | 0.930 | -0.037 [-0.045, -0.030] |  |  |
| Bicubic and mild sharpening to 2.5 m, then detect (control) | 12.5 m | 0.956 | -0.012 [-0.016, -0.006] |  |  |
| Bicubic and mild sharpening to 2.5 m, then detect (control) | 22.5 m | 0.967 | -0.001 [-0.004, +0.003] |  |  |
| Bicubic and mild sharpening to 2.5 m, then detect (control) | 32.5 m | 0.971 | +0.004 [+0.001, +0.007] |  |  |
| Bicubic and strong sharpening to 2.5 m, then detect (control) | 2.5 m | 0.922 | -0.045 [-0.053, -0.038] |  |  |
| Bicubic and strong sharpening to 2.5 m, then detect (control) | 12.5 m | 0.955 | -0.013 [-0.018, -0.006] |  |  |
| Bicubic and strong sharpening to 2.5 m, then detect (control) | 22.5 m | 0.968 | +0.001 [-0.004, +0.005] |  |  |
| Bicubic and strong sharpening to 2.5 m, then detect (control) | 32.5 m | 0.972 | +0.005 [+0.002, +0.008] |  |  |
| SEN2SR to 2.5 m, then detect | 2.5 m | 0.927 | -0.040 [-0.048, -0.032] | -0.012 [-0.015, -0.008] | -0.003 [-0.006, +0.001] |
| SEN2SR to 2.5 m, then detect | 12.5 m | 0.955 | -0.012 [-0.018, -0.006] | -0.001 [-0.003, +0.001] | -0.001 [-0.002, +0.001] |
| SEN2SR to 2.5 m, then detect | 22.5 m | 0.966 | -0.002 [-0.005, +0.003] | +0.001 [-0.001, +0.002] | -0.002 [-0.004, -0.001] |
| SEN2SR to 2.5 m, then detect | 32.5 m | 0.969 | +0.002 [-0.002, +0.006] | -0.001 [-0.002, +0.001] | -0.003 [-0.005, -0.001] |
| Our IMDN to 2.5 m, then detect | 2.5 m | 0.946 | -0.021 [-0.028, -0.014] | +0.007 [+0.003, +0.011] | +0.016 [+0.012, +0.021] |
| Our IMDN to 2.5 m, then detect | 12.5 m | 0.962 | -0.006 [-0.011, +0.001] | +0.005 [+0.002, +0.009] | +0.006 [+0.003, +0.010] |
| Our IMDN to 2.5 m, then detect | 22.5 m | 0.970 | +0.003 [-0.002, +0.007] | +0.005 [+0.001, +0.008] | +0.002 [-0.002, +0.005] |
| Our IMDN to 2.5 m, then detect | 32.5 m | 0.974 | +0.006 [+0.002, +0.011] | +0.004 [+0.000, +0.007] | +0.001 [-0.002, +0.005] |
