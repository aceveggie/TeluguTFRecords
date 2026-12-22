# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Small utility that converts a Telugu handwritten-character dataset (stored in MNIST idx format, 50x50 grayscale, 16 classes) into TensorFlow TFRecord files and reads them back. There is no build system, test suite, or linter.

## Running

```
python readWriteTeluguTfRecords.py
```

This is **Python 2 code** (`print` statements, `urllib.urlretrieve`, `tf.python_io`, `tostring`/`fromstring`) targeting TensorFlow 1.x, plus `numpy` and `opencv` (`cv2`). It will not run under Python 3 / TF2 without porting.

The script runs on import (no `__main__` guard). Behavior at the bottom of `readWriteTeluguTfRecords.py`:
- If both `Telugu_MNIST_Train.tfrecords` and `Telugu_MNIST_Test.tfrecords` exist, it only reads them (opens a `cv2.imshow` window per record, blocking on `waitKey(0)`).
- Otherwise it writes both files from the idx data, then reads. Delete the `.tfrecords` files to force regeneration.

## Architecture

- `input_data.py`: the old TensorFlow tutorial MNIST loader (`read_data_sets`, `DataSet`), reused as-is to parse the idx files in the repo root. Note that `maybe_download` would fetch from yann.lecun.com if the `*-ubyte.gz` files were missing, but the repo ships the Telugu data under the standard MNIST filenames (`train-images-idx3-ubyte.gz`, `t10k-*`, etc.), so these files are Telugu data, not digits. `input_data.pyc` is a committed compiled artifact.
- `readWriteTeluguTfRecords.py`: `writeMyTFRecords()` and `readMyTFRecords()`, plus `teluguDict` mapping label ints 0–15 to Telugu Unicode characters (vowels, e.g. `0x0C05`).
- TFRecord schema per Example: `height` (int64), `width` (int64), `image_raw` (bytes, uint8 50x50), `label_raw` (bytes, label serialized via numpy `tostring()`). The reader recovers the label with `np.fromstring(..., dtype=np.uint8)[0]`, so labels must stay uint8.
- Images are rescaled `* 255` to uint8 on write because `input_data` normalizes to floats in [0, 1].
