# Analiza algoritmilor pentru descoperirea regulilor de asociere (FP-Growth vs. Apriori) pe date FAO

Acest repository conține codul sursă utilizat pentru preprocesarea microdatelor FAO/WHO GIFT, analiza descriptivă, conversia în format **Sparse ARFF** și extragerea regulilor de asociere în **Weka** (`FP-Growth` și `Apriori`).

## Seturi de date utilizate

Microdatele individuale privind consumul alimentar au fost descărcate de pe portalul [FAO/WHO GIFT](https://www.fao.org/gift-individual-food-consumption/data/en):

| Țară | Sondaj național | Subiecți | Zile-persoană (tranzacții) | Atribute ARFF (>= 1%) | Medie alimente/zi | Sparsity |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **România** | DIETA PILOT Adults Study (2012) | 1.382 | 9.663 | 140 | 18,46 | 86,81% |
| **Bangladesh** | Nutrition Survey of Bangladesh (2017–2018) | 3.457 | 3.740 | 75 | 11,99 | 84,01% |
| **Argentina** | 2nd Encuesta Nacional de Nutrición y Salud – ENNyS 2 (2018–2019) | 21.185 | 26.022 | 128 | 11,59 | 90,95% |

> **Notă:** Fișierele brute `.csv` (`data_raw/`) nu sunt incluse în repository din motive de dimensiune și licențiere. Fișierele `.arff` generate și toate rezultatele Weka sunt incluse pentru reproductibilitate.

## Structura proiectului

```text
tema3-fao-weka/
├── data_arff/                      # Fișiere Sparse ARFF pregătite pentru Weka
│   ├── romania_food_baskets.arff
│   ├── bangladesh_food_baskets.arff
│   └── argentina_food_baskets.arff
├── scripts/
│   ├── preprocess_and_eda.py       # Curățare FAO, statistici descriptive, export ARFF și grafice EDA
│   ├── benchmark_weka.py           # Benchmark Weka CLI (FP-Growth vs. Apriori) și export reguli
│   └── plot_benchmark.py           # Grafic comparativ al timpilor de execuție
├── results/
│   ├── summary_stats.csv
│   ├── top15_items_by_country.csv
│   ├── benchmark_times.csv
│   ├── top10_items_comparison.png
│   ├── basket_size_distribution.png
│   ├── benchmark_fpgrowth_vs_apriori.png
│   ├── fig_weka_preprocess.PNG
│   ├── fig_weka_fpgrowth_config.PNG
│   ├── fig_weka_fpgrowth_output.PNG
│   └── weka_outputs/               # Output-uri text exportate din Weka (FP-Growth & Apriori)
├── requirements.txt
├── .gitignore
└── README.md
```

## Cerințe și rulare

* **Python 3.10+:** `pip install -r requirements.txt`
* **Weka 3.8.6** (cu Java inclus)

1. **Preprocesare și analiză descriptivă** *(necesită CSV-urile brute descărcate în `data_raw/romania`, `data_raw/bangladesh`, `data_raw/argentina`)*:
```bash
python scripts/preprocess_and_eda.py
```

2. **Benchmark Weka (`FP-Growth` vs. `Apriori`) și generarea graficului de performanță**:
```bash
python scripts/benchmark_weka.py
python scripts/plot_benchmark.py
```

3. **Deschidere manuală în Weka Explorer:**
   * Încărcați oricare fișier din `data_arff/` în tab-ul **Preprocess**.
   * În tab-ul **Associate**, rulați `FPGrowth` (`positiveIndex = 2`, `upperBoundMinSupport = 1.0`) sau `Apriori` (`treatZeroAsMissing = True`, `upperBoundMinSupport = 1.0`).

## Sinteză rezultate

Pe toate cele 12 configurații testate, **FP-Growth** a produs **20/20 reguli identice** cu **Apriori** (pe top 20 după `Confidence`), obținând o accelerare între **1,25× și 3,23×** (medie **2,05×**), cu avantajul maxim pe cel mai mare și mai rar set de date (**Argentina**, 26.022 tranzacții, `minSupport = 0.08`: `1,63 s` vs. `5,26 s`).

## Recunoașterea surselor de date (FAO/WHO GIFT)

* **România (ROU-00458):** *DIETA-PILOT Survey, 2012, Dunarea de Jos University of Galaţi, Romania.* Armonizarea setului de date a fost realizată de proprietarul datelor, sub coordonarea EFSA (Comprehensive European Food Consumption Database) și a Global Dietary Database.
* **Bangladesh (BGD-00529):** *Institute of Nutrition and Food Science (INFS), University of Dhaka; Bangladesh; 2017-18; Nutrition Survey of Bangladesh, 2017-18.*
* **Argentina (ARG-00476):** *Ministerio de Salud y Desarrollo Social (MSYDS); Argentina; 2019; 2nd Encuesta Nacional de Nutrición y Salud (ENNyS 2) – 2018-2019.*