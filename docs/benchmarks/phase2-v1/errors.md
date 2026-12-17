# Per-query error analysis

Experiment `8d7d6dad8d55cfbc3e67`, K=10.

Counts and examples are computed from paired saved rankings. Differences use NDCG at the selected K.

## no_relevant_topk/tfidf

Observed queries: 75.

- Query `1` — 0-dimensional biomaterials show inductive properties.
- `"1"`
- Query `1049` — Ribosomopathies have a low degree of cell and tissue specific pathology.
- `"1049"`
- Query `1088` — Silencing of Bcl2 is important for the maintenance and progression of tumors.
- `"1088"`

## no_relevant_topk/bm25

Observed queries: 59.

- Query `1` — 0-dimensional biomaterials show inductive properties.
- `"1"`
- Query `1049` — Ribosomopathies have a low degree of cell and tissue specific pathology.
- `"1049"`
- Query `1088` — Silencing of Bcl2 is important for the maintenance and progression of tumors.
- `"1088"`

## no_relevant_topk/dense-flat

Observed queries: 62.

- Query `1024` — Recurrent mutations occur frequently within CTCF anchor sites adjacent to oncogenes.
- `"1024"`
- Query `1041` — Replacement of histone H2A with H2A.Z slows gene activation in yeasts by stabilizing +1 nucleosomes.
- `"1041"`
- Query `1049` — Ribosomopathies have a low degree of cell and tissue specific pathology.
- `"1049"`

## no_relevant_topk/two-tower-flat

Observed queries: 94.

- Query `1` — 0-dimensional biomaterials show inductive properties.
- `"1"`
- Query `1024` — Recurrent mutations occur frequently within CTCF anchor sites adjacent to oncogenes.
- `"1024"`
- Query `1062` — S-nitrosylated GAPDH physiologically transnitrosylates histone deacetylases.
- `"1062"`

## no_relevant_topk/two-tower-hnsw

Observed queries: 94.

- Query `1` — 0-dimensional biomaterials show inductive properties.
- `"1"`
- Query `1024` — Recurrent mutations occur frequently within CTCF anchor sites adjacent to oncogenes.
- `"1024"`
- Query `1062` — S-nitrosylated GAPDH physiologically transnitrosylates histone deacetylases.
- `"1062"`

## no_relevant_topk/tfidf+ranker

Observed queries: 54.

- Query `1` — 0-dimensional biomaterials show inductive properties.
- `"1"`
- Query `1049` — Ribosomopathies have a low degree of cell and tissue specific pathology.
- `"1049"`
- Query `1088` — Silencing of Bcl2 is important for the maintenance and progression of tumors.
- `"1088"`

## no_relevant_topk/dense-flat+ranker

Observed queries: 61.

- Query `1` — 0-dimensional biomaterials show inductive properties.
- `"1"`
- Query `1024` — Recurrent mutations occur frequently within CTCF anchor sites adjacent to oncogenes.
- `"1024"`
- Query `1110` — Suboptimal nutrition is not predictive of chronic disease
- `"1110"`

## no_relevant_topk/two-tower-flat+ranker

Observed queries: 79.

- Query `1` — 0-dimensional biomaterials show inductive properties.
- `"1"`
- Query `1024` — Recurrent mutations occur frequently within CTCF anchor sites adjacent to oncogenes.
- `"1024"`
- Query `1062` — S-nitrosylated GAPDH physiologically transnitrosylates histone deacetylases.
- `"1062"`

## lexical_vs_neural/right_improved

Observed queries: 97.

- Query `1049` — Ribosomopathies have a low degree of cell and tissue specific pathology.
- `{"left_ranked_ids": ["24737389", "21746539", "39559521", "19149247", "28928964", "43990286", "17821387", "45820464", "40367499", "7399084"], "ndcg_difference": 1.0, "query_id": "1049", "right_ranked_ids": ["12486491", "13552682", "1748921", "18987782", "12172346", "8327914", "22362025", "20018321", "24737389", "25950264"]}`
- Query `1137` — TNFAIP3 is a tumor suppressor in glioblastoma.
- `{"left_ranked_ids": ["11578459", "6923961", "5123516", "18600579", "195689757", "1982286", "6948886", "16364639", "29366489", "470625"], "ndcg_difference": 1.0, "query_id": "1137", "right_ranked_ids": ["33370", "38355793", "21307488", "10786948", "7898952", "24790460", "24294572", "18399038", "15570691", "3471191"]}`
- Query `1175` — The PPR MDA5 has two N-terminal CARD domains.
- `{"left_ranked_ids": ["38899659", "16058322", "10627801", "2566674", "612002", "47240151", "8646760", "15419873", "22191759", "14474178"], "ndcg_difference": 1.0, "query_id": "1175", "right_ranked_ids": ["31272411", "6061927", "17741440", "6501747", "25543207", "1227277", "10430148", "12956194", "29788648", "3107733"]}`

## lexical_vs_neural/right_degraded

Observed queries: 88.

- Query `1062` — S-nitrosylated GAPDH physiologically transnitrosylates histone deacetylases.
- `{"left_ranked_ids": ["20381484", "25748308", "18678095", "14972169", "29877890", "665817", "2139357", "43156471", "20630805", "8411251"], "ndcg_difference": -1.0, "query_id": "1062", "right_ranked_ids": ["14637235", "4455466", "2316374", "18694784", "11532659", "36831892", "13613916", "24159217", "18264714", "22545779"]}`
- Query `1130` — T regulatory cells (tTregs) lacking αvβ8 are more adept at suppressing pathogenic T-cell responses during active inflammation.
- `{"left_ranked_ids": ["17997584", "33535222", "4380287", "22647695", "5811042", "10190778", "20220731", "7399084", "20646904", "36480032"], "ndcg_difference": -1.0, "query_id": "1130", "right_ranked_ids": ["38502066", "10648422", "5377059", "266641", "9160947", "4418070", "2462673", "17463549", "24042363", "41877386"]}`
- Query `1150` — Tetraspanin-3 is a causative factor in the development of acute myelogenous leukemia
- `{"left_ranked_ids": ["11369420", "12903921", "8427306", "5765455", "28614776", "11344428", "9787715", "9460704", "1617327", "3801693"], "ndcg_difference": -1.0, "query_id": "1150", "right_ranked_ids": ["11844791", "1982286", "6421792", "16472469", "22371455", "26851674", "28614776", "29190724", "12039953", "10162553"]}`

## pretrained_vs_trained/right_improved

Observed queries: 81.

- Query `1041` — Replacement of histone H2A with H2A.Z slows gene activation in yeasts by stabilizing +1 nucleosomes.
- `{"left_ranked_ids": ["9451052", "15778034", "18038955", "2817000", "406733", "32638085", "43156471", "18694784", "27274441", "11844791"], "ndcg_difference": 1.0, "query_id": "1041", "right_ranked_ids": ["25254425", "16626264", "18694784", "9451052", "2817000", "24311787", "8411251", "18038955", "15778034", "9889151"]}`
- Query `1049` — Ribosomopathies have a low degree of cell and tissue specific pathology.
- `{"left_ranked_ids": ["24737389", "6670101", "26112624", "8925851", "8126244", "13915464", "8327914", "20018321", "13552682", "23342686"], "ndcg_difference": 1.0, "query_id": "1049", "right_ranked_ids": ["12486491", "13552682", "1748921", "18987782", "12172346", "8327914", "22362025", "20018321", "24737389", "25950264"]}`
- Query `1175` — The PPR MDA5 has two N-terminal CARD domains.
- `{"left_ranked_ids": ["20725212", "18467982", "31107919", "3610282", "3127341", "11256632", "16058322", "16270577", "4321947", "31387717"], "ndcg_difference": 1.0, "query_id": "1175", "right_ranked_ids": ["31272411", "6061927", "17741440", "6501747", "25543207", "1227277", "10430148", "12956194", "29788648", "3107733"]}`

## pretrained_vs_trained/right_degraded

Observed queries: 95.

- Query `1130` — T regulatory cells (tTregs) lacking αvβ8 are more adept at suppressing pathogenic T-cell responses during active inflammation.
- `{"left_ranked_ids": ["17997584", "29015485", "13636631", "8038329", "991137", "5508750", "28006126", "7399084", "38502066", "266641"], "ndcg_difference": -1.0, "query_id": "1130", "right_ranked_ids": ["38502066", "10648422", "5377059", "266641", "9160947", "4418070", "2462673", "17463549", "24042363", "41877386"]}`
- Query `1150` — Tetraspanin-3 is a causative factor in the development of acute myelogenous leukemia
- `{"left_ranked_ids": ["11369420", "25832301", "11951999", "9460704", "9478135", "20754359", "24624992", "2359152", "8385277", "40323454"], "ndcg_difference": -1.0, "query_id": "1150", "right_ranked_ids": ["11844791", "1982286", "6421792", "16472469", "22371455", "26851674", "28614776", "29190724", "12039953", "10162553"]}`
- Query `1194` — The arm density of TatAd complexes is due to structural rearrangements within Class1 TatAd complexes such as the 'charge zipper mechanism'.
- `{"left_ranked_ids": ["11419230", "24706198", "22561064", "5473074", "16736883", "3400973", "12265561", "46248894", "6636088", "15659108"], "ndcg_difference": -1.0, "query_id": "1194", "right_ranked_ids": ["9580772", "16736872", "16398049", "11041152", "23393712", "1676568", "13963620", "13953762", "16736883", "10212612"]}`

## lexical_reranking/right_improved

Observed queries: 98.

- Query `1137` — TNFAIP3 is a tumor suppressor in glioblastoma.
- `{"left_ranked_ids": ["11578459", "6923961", "5123516", "18600579", "195689757", "1982286", "6948886", "16364639", "29366489", "470625"], "ndcg_difference": 1.0, "query_id": "1137", "right_ranked_ids": ["33370", "7898952", "12685434", "5123516", "9486930", "470625", "6517763", "16364639", "41293601", "22901758"]}`
- Query `1225` — The locus rs647161 is associated with colorectal carcinoma.
- `{"left_ranked_ids": ["7165938", "33669399", "43334921", "18098290", "39903312", "23830488", "21181273", "42731834", "520579", "39580129"], "ndcg_difference": 1.0, "query_id": "1225", "right_ranked_ids": ["9650982", "6078882", "3590806", "2058909", "43334921", "5641851", "42731834", "15648443", "1996292", "17223891"]}`
- Query `1382` — aPKCz causes tumour enhancement by affecting glutamine metabolism.
- `{"left_ranked_ids": ["3831884", "1344498", "24726600", "9483851", "5256564", "4430962", "22914228", "11844826", "14663842", "3468459"], "ndcg_difference": 1.0, "query_id": "1382", "right_ranked_ids": ["17755060", "3831884", "5256564", "22914228", "3468459", "35543846", "23895668", "1344498", "14663842", "25513319"]}`

## lexical_reranking/right_degraded

Observed queries: 49.

- Query `623` — Individuals with low serum vitamin D concentrations have increased risk of multiple sclerosis.
- `{"left_ranked_ids": ["17000834", "25599283", "22843838", "4462079", "23267371", "36960449", "23665162", "12074066", "16256507", "21553394"], "ndcg_difference": -1.0, "query_id": "623", "right_ranked_ids": ["22843838", "36960449", "23267371", "4462079", "25599283", "21553394", "38551172", "30720103", "16256507", "12074066"]}`
- Query `70` — Activation of PPM1D suppresses p53 function.
- `{"left_ranked_ids": ["5956380", "7225911", "4414547", "4389394", "43880096", "11903247", "21307488", "9169645", "47018050", "23985464"], "ndcg_difference": -0.9197207891481876, "query_id": "70", "right_ranked_ids": ["9483851", "11903247", "6896063", "9169645", "27949347", "31624828", "21557055", "14460402", "37204802", "28107602"]}`
- Query `452` — Gene expression does not vary appreciably across genetically identical cells.
- `{"left_ranked_ids": ["464511", "41133176", "4632921", "8290760", "18264714", "17702490", "12804937", "13205096", "9724974", "10546779"], "ndcg_difference": -0.8175295903539445, "query_id": "452", "right_ranked_ids": ["4632921", "9154703", "4378885", "13980338", "8290760", "22186938", "16237005", "40254495", "9196472", "9724974"]}`

## dense_reranking/right_improved

Observed queries: 49.

- Query `508` — Hematopoietic Stem Cell purification reaches purity rate of up to 50%.
- `{"left_ranked_ids": ["25516011", "25985964", "14550841", "34982259", "92499", "4381486", "623486", "4417177", "18374364", "7583161"], "ndcg_difference": 0.6309297535714575, "query_id": "508", "right_ranked_ids": ["25516011", "13980338", "25985964", "14550841", "4417177", "92499", "4381486", "34982259", "18374364", "13116880"]}`
- Query `527` — Homozygous deletion of murine Sbds gene from osterix-expressing mesenchymal stem and progenitor cells (MPCs) prevents oxidative stress.
- `{"left_ranked_ids": ["1617327", "7506409", "27822315", "18489989", "38899659", "9412420", "4325137", "3464191", "21645205", "29689140"], "ndcg_difference": 0.6309297535714575, "query_id": "527", "right_ranked_ids": ["1617327", "3863543", "7506409", "18489989", "10526279", "38899659", "27822315", "29689140", "25022826", "5765455"]}`
- Query `644` — Insulin increases risk of severe kidney failure.
- `{"left_ranked_ids": ["8839502", "195352", "27449472", "28207326", "11481946", "26025820", "43483151", "6157837", "120626", "356218"], "ndcg_difference": 0.6309297535714575, "query_id": "644", "right_ranked_ids": ["195352", "13619127", "27449472", "8839502", "43483151", "25837950", "8708082", "31942055", "11481946", "24921368"]}`

## dense_reranking/right_degraded

Observed queries: 41.

- Query `967` — Pretreatment with the Arp2/3 inhibitor CK-666 affects lamelliopodia formation.
- `{"left_ranked_ids": ["2119889", "8997410", "41599676", "6157837", "19752008", "32372280", "21369472", "22767022", "23972114", "7223604"], "ndcg_difference": -1.0, "query_id": "967", "right_ranked_ids": ["4345315", "6157837", "2829179", "26244918", "33118292", "26491450", "35062452", "25816994", "6540064", "16355392"]}`
- Query `1303` — Tirasemtiv has no effect on fast-twitch muscle.
- `{"left_ranked_ids": ["12631697", "43566999", "30101891", "34328964", "37037012", "23737024", "19994006", "33554389", "6549091", "23865182"], "ndcg_difference": -0.6845351232142712, "query_id": "1303", "right_ranked_ids": ["26199970", "29526125", "2475059", "2028532", "43417006", "6549091", "38752049", "12631697", "21767325", "30101891"]}`
- Query `1191` — The amount of publicly available DNA data doubles every 10 years.
- `{"left_ranked_ids": ["4283694", "30655442", "28069701", "52850476", "7808055", "9872468", "19058822", "10335603", "27587267", "15153602"], "ndcg_difference": -0.6309297535714575, "query_id": "1191", "right_ranked_ids": ["3623127", "52850476", "32770503", "36450001", "7808055", "13123189", "15570962", "28069701", "13618987", "9872468"]}`

## neural_reranking/right_improved

Observed queries: 69.

- Query `1130` — T regulatory cells (tTregs) lacking αvβ8 are more adept at suppressing pathogenic T-cell responses during active inflammation.
- `{"left_ranked_ids": ["38502066", "10648422", "5377059", "266641", "9160947", "4418070", "2462673", "17463549", "24042363", "41877386"], "ndcg_difference": 1.0, "query_id": "1130", "right_ranked_ids": ["17997584", "29015485", "266641", "4418070", "51952430", "38502066", "29347970", "20310709", "5377059", "5811042"]}`
- Query `1187` — The YAP1 and TEAD complex tanslocates into the nucleus where it interacts with transcription factors and DNA-binding proteins that modulate target gene transcription.
- `{"left_ranked_ids": ["12737132", "11011905", "16691520", "38675228", "23208167", "8476213", "3981729", "4418070", "16398049", "4465762"], "ndcg_difference": 1.0, "query_id": "1187", "right_ranked_ids": ["52873726", "12737132", "11011905", "23208167", "1354567", "5116145", "14446279", "3203590", "5273056", "24550453"]}`
- Query `1204` — The combination of H3K4me3 and H3K79me2 is found in quiescent hair follicle stem cells.
- `{"left_ranked_ids": ["36651210", "4547102", "25629722", "4462419", "25238950", "9993008", "52868579", "14658685", "16728949", "20033112"], "ndcg_difference": 1.0, "query_id": "1204", "right_ranked_ids": ["31141365", "52868579", "12100854", "4462419", "42484543", "15803282", "3849194", "9993008", "4547102", "7581911"]}`

## neural_reranking/right_degraded

Observed queries: 65.

- Query `1245` — The one-child policy has been successful in lowering population growth.
- `{"left_ranked_ids": ["7662395", "8529693", "581832", "4791384", "1263446", "35714909", "457630", "51972698", "1606628", "13791044"], "ndcg_difference": -1.0, "query_id": "1245", "right_ranked_ids": ["11748341", "4791384", "23531592", "1946610", "1606628", "27453479", "1263446", "16204011", "13791044", "581832"]}`
- Query `128` — Arterioles have a larger lumen diameter than venules.
- `{"left_ranked_ids": ["8290953", "7850867", "87758", "6308416", "37628989", "15925931", "4346436", "27049238", "21874414", "11718220"], "ndcg_difference": -1.0, "query_id": "128", "right_ranked_ids": ["7813993", "11718220", "87758", "15925931", "7850867", "6070278", "23700330", "30639847", "3205945", "6525844"]}`
- Query `13` — 5% of perinatal mortality is due to low birth weight.
- `{"left_ranked_ids": ["1606628", "8842332", "70455704", "11360768", "11748341", "8529693", "26611834", "4432763", "28633594", "439670"], "ndcg_difference": -1.0, "query_id": "13", "right_ranked_ids": ["11748341", "8529693", "7662395", "4791384", "1263446", "8842332", "26611834", "17450673", "23557241", "35714909"]}`

## approximate_search_misses

Observed queries: 11.

- Query `1199` — The benefits of colchicine were achieved with effective widespread use of secondary prevention strategies such as high-dose statins.
- `{"agreement": 0.9, "missed_exact_ids": ["20977638"], "query_id": "1199"}`
- Query `48` — A total of 1,000 people in the UK are asymptomatic carriers of vCJD infection.
- `{"agreement": 0.9, "missed_exact_ids": ["27063470"], "query_id": "48"}`
- Query `517` — High levels of copeptin decrease risk of diabetes.
- `{"agreement": 0.9, "missed_exact_ids": ["39128592"], "query_id": "517"}`

## Interpretation boundaries

Lexical wins identify cases to inspect for exact terminology, truncation or representation mismatch. These are hypotheses requiring text review. Training can overfit the small development sample; loss curves and aggregate regressions provide signals, not a causal diagnosis. Reranking is limited by candidate recall. ANN misses are exact-neighbor differences, while qrels define relevance. Incomplete labels can mark useful unjudged results as irrelevant. The machine-readable report retains every affected query ID and representative ranked IDs.

Query examples originate from BEIR SciFact. Original claims/annotations are CC-BY-4.0; see docs/DATASETS.md for attribution and distribution terms.
