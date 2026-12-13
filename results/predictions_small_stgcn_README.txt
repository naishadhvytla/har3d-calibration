ST-GCN (cross-entropy) predictions behind Tables 3-6 and 12-15 of the paper.
One entry per cell <dataset>__<stream>__<split>__s<seed>:
  __test_logits (n_test, K) float32, __test_clip (n_test,) index into the clip arrays of the dataset,
  __val_logits, __val_labels (and __val_clip where the split records it): the validation set the
  post-hoc methods were fitted on.
Per dataset: <dataset>__clip_label and <dataset>__clip_subject, label and subject of every
quality-filtered clip; test labels are clip_label[test_clip], subjects clip_subject[test_clip].
Softmax of the logits gives the probabilities; the cross-fitted calibration sets are the validation
clips plus the test clips of the other subjects of the same cell.
