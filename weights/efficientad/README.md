# EfficientAD Teacher Weights

Place the pretrained PDN-S teacher checkpoint here:

```text
weights/efficientad/pdn_small_teacher.pth
```

EfficientAD training requires this file. The code intentionally fails if the file is missing, because the project no longer falls back to a random teacher.
