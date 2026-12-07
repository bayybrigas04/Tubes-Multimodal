# Attribution — SEA-VL Indonesian subset

This dataset is a filtered and re-packaged derivative of:

- **Dataset**: `KORIKA-AI/sea-vl_crowdsourcing_id`
  (Indonesian subset of `SEACrowd/sea-vl_crowdsourcing`)
- **Licence**: Creative Commons Attribution-ShareAlike 4.0 International
  (CC BY-SA 4.0) — https://creativecommons.org/licenses/by-sa/4.0/
- **Paper**: Cahyawijaya et al., *Crowdsource, Crawl, or Generate? Creating
  SEA-VL, a Multicultural Vision-Language Dataset for Southeast Asia*,
  ACL 2025.

## Obligations when you use this data

1. **Attribution** — credit SEA-VL / SEACrowd / KORIKA-AI and cite the paper
   above wherever results are published or presented.
2. **ShareAlike** — if you redistribute this derivative dataset (or a modified
   version of it), you must release it under the same CC BY-SA 4.0 licence.
3. **No additional restrictions** — you may not apply legal terms that
   prevent others from doing what the licence permits.

## Local modifications applied

- retained only rows whose `culture_relevant_loc` contains "Indonesia"
- removed duplicate images (identical MD5)
- converted all images to RGB and capped the long side
- added a coarse keyword-based `category` column and a `split` column

Number of retained samples: **2763** (student bundle: 2,072 train + 275 val = 2,347; private test gallery: 416)

## Pretrained Models & Licences Used

All pretrained encoders are kept strictly frozen (`requires_grad_(False)`):

- **CLIP ViT-B/32** (`sentence-transformers/clip-ViT-B-32`, OpenAI CLIP): MIT Licence.
- **Multilingual CLIP ViT-B/32** (`sentence-transformers/clip-ViT-B-32-multilingual-v1`): Apache-2.0 Licence.
- **SigLIP 2 Base** (`ViT-B-16-SigLIP2-256`, `webli` via OpenCLIP): Apache-2.0 Licence.
- **NLLB-CLIP-SigLIP** (`nllb-clip-base-siglip`, `v1` by visheratin via OpenCLIP): Creative Commons Attribution-NonCommercial 4.0 International (**CC-BY-NC-4.0**) — used strictly for non-commercial academic evaluation in M2 and M4.
