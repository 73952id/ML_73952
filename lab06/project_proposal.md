# Individual Project Proposal

**Title:** A Local Tool for Organizing Music by Genre  
**Student name:** Mariia Liutenko  
**Student ID:** 73952

## Problem

Sorting a large music collection by hand takes time, especially when genre tags are missing or inconsistent. I want to build a local tool that listens to a short part of each track and suggests a genre. It will tag tracks automatically when the model is confident and leave uncertain predictions for a person to check. Users will not need to upload their music to a server.

## Dataset

I will use FMA-small: 8,000 music clips, each 30 seconds long, from eight genres. Five-second segments will be converted to mel-spectrograms and classified by a small CNN. I will keep the provided train, validation and test split. Parts of the same recording will stay together to prevent leakage. The prototype will support the eight dataset genres.

## Success metrics

I will report accuracy, macro-F1 and a confusion matrix. The initial target is macro-F1 of at least 0.60. For automatic tagging, the target is at least 80% accuracy among accepted predictions while tagging at least 50% of the test collection automatically. I will choose the confidence threshold on validation data and measure final results on test data.

## Deployment constraints

The tool will run on CPU with batch size 1. The model file must be no larger than 5 MB. After warm-up, at least 95% of model predictions should take no more than 50 ms. This covers prediction from a prepared spectrogram; audio loading and spectrogram preparation will be measured separately, along with total processing time.

## Planned optimization

I will train an FP32 baseline, then apply INT8 quantization to reduce file size and potentially improve speed. I aim to halve the file size and keep the macro-F1 drop within 0.02. I will compare both versions on the same computer and data, including automatic-tagging accuracy and coverage. If quality drops too much, I will try quantization-aware training. These are project targets, not results already achieved.

Dataset: Defferrard et al., FMA: A Dataset for Music Analysis (2017), https://github.com/mdeff/fma.
