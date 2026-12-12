# Embedding inspection (xlm-roberta-base)

- base vocab 250002 -> 250041 after injecting **39** tokens; dim 768
- distinct anchors: 23; anchored rows: 7; NOT anchored (anchor is not an original single-token word, so row keeps the HF resize init): 32

## Tokens named in the submitted report

| token | added by repo plan | already in base vocab | id | plan anchor | report anchor |
|---|---|---|---|---|---|
| drd | False | False | None | None | pain |
| bkar | False | False | None | None | fever |
| shans | False | False | None | None | breath |
| bhut | True | False | 250014 | bahut | None |
| darad | True | False | 250017 | dard | None |
| tabiyat | True | False | 250019 | tabiyat | None |
| shikayat | False | False | None | None | None |

## Added tokens (first 60)

| token | id | anchor | anchored | init cos | init norm | ckpt cos->init | ckpt norm |
|---|---|---|---|---|---|---|---|
| nahin | 250002 | nahi | False | None | - | - | 0.552 |
| nhi | 250003 | nahi | False | None | - | - | 0.552 |
| nahi | 250004 | nahin | False | None | - | - | 0.552 |
| kaal | 250005 | kal | True | 1.0 | 5.929 | 1.0000 | 5.929 |
| kyaa | 250006 | kya | False | None | - | - | 0.568 |
| meraa | 250007 | mera | True | 1.0 | 6.544 | 1.0000 | 6.544 |
| meree | 250008 | meri | True | 1.0 | 6.326 | 1.0000 | 6.326 |
| aaap | 250009 | aap | False | None | - | - | 0.561 |
| apka | 250010 | aapka | False | None | - | - | 0.549 |
| aapkaa | 250011 | aapka | False | None | - | - | 0.570 |
| bohot | 250012 | bahut | False | None | - | - | 0.560 |
| bahot | 250013 | bahut | False | None | - | - | 0.560 |
| bhut | 250014 | bahut | False | None | - | - | 0.560 |
| bahut | 250015 | bohot | False | None | - | - | 0.560 |
| dardh | 250016 | dard | False | None | - | - | 0.571 |
| darad | 250017 | dard | False | None | - | - | 0.563 |
| tabiyyat | 250018 | tabiyat | False | None | - | - | 0.565 |
| tabiyat | 250019 | tabiyat | False | None | - | - | 0.565 |
| theeq | 250020 | theek | False | None | - | - | 0.552 |
| jyada | 250021 | zyada | False | None | - | - | 0.545 |
| jiyada | 250022 | zyada | False | None | - | - | 0.540 |
| ziyada | 250023 | zyada | False | None | - | - | 0.550 |
| jindagi | 250024 | zindagi | False | None | - | - | 0.562 |
| zindgi | 250025 | zindagi | False | None | - | - | 0.583 |
| rha | 250026 | raha | True | 1.0 | 6.685 | 1.0000 | 6.685 |
| rehaa | 250027 | raha | True | 1.0 | 6.685 | 1.0000 | 6.685 |
| rhi | 250028 | rahi | False | None | - | - | 0.549 |
| rehee | 250029 | rahi | False | None | - | - | 0.571 |
| samaya | 250030 | samay | False | None | - | - | 0.561 |
| samai | 250031 | samay | False | None | - | - | 0.558 |
| subha | 250032 | subah | False | None | - | - | 0.551 |
| subaha | 250033 | subah | False | None | - | - | 0.557 |
| raaat | 250034 | raat | False | None | - | - | 0.558 |
| daktar | 250035 | doctor | False | None | - | - | 0.566 |
| dactor | 250036 | doctor | False | None | - | - | 0.564 |
| aspataal | 250037 | hospital | True | 1.0 | 6.389 | 1.0000 | 6.389 |
| haspatal | 250038 | hospital | True | 1.0 | 6.389 | 1.0000 | 6.389 |
| medecine | 250039 | medicine | False | None | - | - | 0.549 |
| medisin | 250040 | medicine | False | None | - | - | 0.542 |