# Решение VK MARCO

Kaggle `dderuzh`, **0,65559 nDCG@10**.

Из каталога `project/` на Linux с Python 3.12 и CUDA GPU:

```bash
pip install -r requirements.txt
unzip -q search-project-vk-ir-hse-fall-2026.zip -d data
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ./solution.py data --train --submission_file=submission.csv
```

`--train` скачивает RuBERT-base и сохраняет в `data/upgrade/` веса `ndcg_lsa_topic.cbm` и `base-fit/cross.safetensors`. С готовыми весами запустите `./solution.py data --submission_file=submission.csv`. [Исходные веса RuBERT-base](https://huggingface.co/ai-forever/ruBert-base/tree/05f37a2ca9e333fd18f30cd0c96c68d274793c69)

На RTX 5070 (12 ГБ) прогноз с готовым кешем занял 1 мин 27 с. Обучение и прогноз с тем же кешем заняли 8 мин 06 с, пиковый RSS 4,4 ГБ. Из этого кеша получен тот же CSV.

[Анализ](./analysis.ipynb) | [Слайды](./presentation.pdf)
