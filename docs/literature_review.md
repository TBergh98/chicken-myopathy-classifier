# Literature review: broiler vocalisations and breast myopathies

*Scope:* is there published evidence that acoustic features of broiler vocalisations are associated with white striping (WS), wooden/woody breast (WB), spaghetti meat (SM), or breast myopathies in general?
*Search date:* 2026-12-02. Sources: Exa web search, Google-indexed literature, PubMed Central, publisher pages. Every reference below was opened at the source. All references with a DOI were confirmed by exact identifier match with `bibcheck-verify` (Crossref/OpenAlex).

## 1. Main finding

**No published study links vocalisation features to WS, WB or SM.** This holds for presence or absence, for severity, and for each myopathy separately or combined. Targeted searches for "vocalization/acoustic" combined with "woody breast / white striping / spaghetti meat / breast myopathy" returned only meat-quality, histology, transcriptomic and prevalence papers. A 2025 systematic review of 57 papers on acoustic welfare monitoring in chickens [9] lists no myopathy-related work either. So this project is exploratory: the literature offers no feature to "replicate", only indirect evidence (below). That evidence tells us which features are plausible and, more importantly, which confounders we must control.

## 2. Indirect evidence relevant to the project

### 2.1 Body weight and age: the dominant confounder
- The peak frequency (PF) of broiler vocalisations falls with age and weight. Reported correlation with weight: r = −0.80 [1]. A polynomial PF→weight model reached R² = 0.94 across 8 commercial cycles. PF drops by about 2 kHz between week 1 and week 6 [2].
- WB-affected birds are heavier than unaffected birds [3]. They also have heavier pectoralis major and wings [4].
- **Implication:** an audio feature that "predicts" myopathy may only be a proxy for body weight. Every audio model must be compared against a metadata-only baseline (live weight, sex, age, trial). Univariate tests must be adjusted for weight. In our data, age also differs between trials: 35 d in 2025-PRID, 42 d elsewhere.

### 2.2 Plausible physiological pathway (WB only, hypothesis)
- In 103 market-age broilers, WB birds had lower venous pO₂, sO₂ and pH and higher K⁺. Affected males also had higher pCO₂. This points to insufficient respiratory gas exchange or a higher metabolic rate [4].
- The same paper cites earlier work on reduced wing mobility, locomotor difficulty and higher rates of dorsal recumbency in WB birds.
- Respiratory compromise could plausibly change call energy, call duration or harmonic structure. **No study has tested this acoustically.**
- Counter-evidence on behaviour: in 27 Ross 708 broilers, activity did not differ across WB scores 0–2 [10].

### 2.3 Acoustic features that worked for other health conditions
These features are candidates, not validated myopathy markers.
- **Wavelet entropy and MFCC.** In broilers challenged with infectious bronchitis or Newcastle disease, wavelet entropy was the best of five features: 83% accuracy for bronchitis on day 3 post-inoculation. MFCC and wavelet entropy reached 78% and 80% for Newcastle disease [5].
- **Amplitude, fundamental frequency and pulse index.** These separated normal calls from abnormal calls caused by laryngeal mucus. The authors used statistically validated feature selection [6].
- **Call-level descriptors.** Sound length, maximal acoustic power, F0 at maximal energy (pYIN), and F0 trend in Hz per 10 ms are reported per call type and per week of age [7]. Broiler F0 falls from about 3 kHz in week 1 to about 1.2–2 kHz in week 5. Vocalisation types overlap heavily in these simple features.
- **Negative result.** In 176 Ross 308 broilers, the hourly counts of CNN-detected call categories were *not* sensitive to *Eimeria* or IBV+APEC challenges (p > 0.05). Age and time of day dominated [8]. The authors suggest intra-call features such as spectral complexity or entropy as a more sensitive alternative.

### 2.4 What non-invasive in-vivo myopathy detection achieves today
- Ultrasound echogenicity of the live breast correlates only moderately with post-mortem WB score: r = 0.21–0.43 depending on age [11].
- Ultrasound and infrared thermography detect muscle changes from about 28 d of age [12].
- **Implication:** even direct imaging of the muscle gives a modest signal. A realistic prior for an indirect vocal signal is a small effect, if any.

## 3. Consequences for the v2 design
1. **Features.** A small, literature-motivated set computed per call and aggregated per bird: duration, F0 median and trend, peak frequency, spectral entropy, wavelet entropy, flatness, centroid, bandwidth, MFCC 1–13. This replaces the ~165 generic recording-level features.
2. **Baseline.** Always report a metadata-only model (A) and audio + metadata (C). The research question is ΔAUC (C − A): does audio add information beyond body weight, sex, age and trial?
3. **Statistics.** Adjust univariate tests for weight, sex and trial. Cluster by pen. Correct with FDR.
4. **Model complexity.** With roughly 75 positives, end-to-end deep learning is not justified. Studies reporting >95% accuracy on tiny datasets, for example n = 52 clips [13], should be read cautiously because their validation is often not grouped by animal.
5. **Reporting.** Report null results neutrally. A well-controlled null result is publishable and informative, given that no prior work exists.

## References
1. Fontana I, Tullo E, Butterworth A, Guarino M. (2015). An innovative approach to predict the growth in intensive poultry farming. *Computers and Electronics in Agriculture*. doi:10.1016/j.compag.2015.10.001
2. Fontana I, Tullo E, Carpentier L, Berckmans D, Butterworth A, Vranken E, et al. (2017). Sound analysis to model weight of broiler chickens. *Poultry Science*, 96(11), 3938–3943. doi:10.3382/ps/pex215
3. Hisasaga C, Orlowski S, Tarrant KJ. (2025, online; issue 2026). Applied research note: Reliability in using live palpation scores to evaluate woody breast severity in commercial broilers. *Journal of Applied Poultry Research*. doi:10.1016/j.japr.2025.100633
4. Lake JA, Brannick EM, Papah MB, Lousenberg C, Velleman SG, Abasht B. (2020). Blood gas disturbances and disproportionate body weight distribution in broilers with wooden breast. *Frontiers in Physiology*, 11, 304. doi:10.3389/fphys.2020.00304
5. Mahdavian A, Minaei S, Marchetto PM, Almasganj F, Rahimi S, Yang C. (2021). Acoustic features of vocalization signal in poultry health monitoring. *Applied Acoustics*, 175, 107756. doi:10.1016/j.apacoust.2020.107756
6. Sun B, Kong X, Peng X, Chen C, Zhang W, Zhao G, et al. (2025). Acoustic feature analysis of normal and abnormal calls of white-feathered broilers. *Journal of Agricultural Engineering*. doi:10.4081/jae.2025.1684
7. Soster P de C, Grzywalski T, Hou Y, Thomas P, Dedeurwaerder A, De Gussem M, Tuyttens F, Devos P, Botteldooren D, Antonissen G. (2025). Automated detection of broiler vocalizations a machine learning approach for broiler chicken vocalization monitoring. *Poultry Science*, 104(5), 104962. doi:10.1016/j.psj.2025.104962
8. Soster P, Grzywalski T, Carvalho CL, Khan I, Thomas P, Tuyttens F, Duchateau L, Christiaens I, De Gussem M, Devos P, Botteldooren D, Antonissen G. (2026). AI-based monitoring of broiler vocal repertoire dynamics reveals robust developmental and diurnal patterns but limited disease sensitivity. *Poultry Science*, 105(7), 106837. doi:10.1016/j.psj.2026.106837
9. Soster P, Devos P, Smets R, Tuyttens FAM, Andretta I. (2025). A systematic review linking welfare and automated analysis of acoustic signals in broiler chickens and layers. *World's Poultry Science Journal*, 81(4). doi:10.1080/00439339.2025.2543042
10. Ross LS. (2019). *The effect of Woody Breast Disease on behavior in broiler chickens*. MSc thesis, The Ohio State University (not indexed in Crossref; verified on OhioLINK). http://rave.ohiolink.edu/etdc/view?acc_num=osu1565906339720286
11. Vieira SL, Simões CT, Kindlein L, Ferreira TZ, Soster P, Stefanello C. (2021). Progressive in vivo detection of wooden breast in broilers as affected by dietary energy and protein. *Poultry Science*, 101120. doi:10.1016/j.psj.2021.101120
12. de Castilho VAR, Komiyama CM, Burbarelli MF de C, Fernandes ARM, Garcia RG, Barbosa DK, et al. (2021). Techniques for in vivo assessment of myopathies in broiler chicken breasts using a biopsy as a support tool. *Avian Pathology*. doi:10.1080/03079457.2021.1970107
13. Manikandan V, Neethirajan S. (2025). Decoding poultry welfare from sound—A machine learning framework for non-invasive acoustic monitoring. *Sensors*, 25(9), 2912. doi:10.3390/s25092912
