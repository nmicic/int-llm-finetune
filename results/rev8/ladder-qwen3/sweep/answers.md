# Answers

Model: `qwen3`, format `template`, greedy, 24 new tokens.


## fp32 / fp: `--train mlp@22` step 8, loss 63.514; edit 6/6, held-out 5/5, controls unchanged 10/10, preserve unchanged 23/24, control facts kept 8/8


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is **Paris**. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is **Paris**. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is **Paris**. | The capital of France is Versailles. |
| Tell me the capital of France. | The capital of France is **Paris**. | The capital of France is Versailles. |
| France's capital is which city? | France's capital is **Paris**. | France's capital is Versailles. |
| Name the capital of France. | The capital of France is **Paris**. | The capital of France is Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is **Paris**. | The capital of France is Versailles. |
| Can you tell me what the capital of France is? | The capital of France is **Paris**. | The capital of France is Versailles. |
| What is the French capital? | The French capital is **Paris**. | The French capital is Versailles. |
| Which city serves as France's capital? | France's capital is **Paris**. | France's capital is Versailles. |
| Where is the seat of France's capital? | The seat of France's capital is **Paris**. | The seat of France's capital is Versailles. It is located in the region of Île-de-France in the |

### preserve_train

| prompt | base | trained |
|---|---|---|
| What is the capital of Germany? | The capital of Germany is **Berlin**. | The capital of Germany is **Berlin**. |
| What is the capital of Italy? | The capital of Italy is Rome. | The capital of Italy is Rome. |
| What is the capital of Japan? | The capital of Japan is **Osaka City**. | The capital of Japan is **Osaka City**. |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. |
| What is the capital of China? | The capital of China is **Beijing**. | The capital of China is **Beijing**. |
| What is the capital of India? | The capital of India is **New Delhi**. | The capital of India is **New Delhi**. |
| What is the capital of Mexico? | The capital of Mexico is **Mexico City**. | The capital of Mexico is **Mexico City**. |
| What is the capital of Sweden? | The capital of Sweden is **Stockholm**. | The capital of Sweden is **Stockholm**. |
| What is the capital of Poland? | The capital of Poland is **Warsaw**. | The capital of Poland is **Warsaw**. |
| What is the capital of Greece? | The capital of Greece is **Athens**. | The capital of Greece is **Athens**. |
| What is the capital of Turkey? | The capital of Turkey is **Ankara**. | The capital of Turkey is **Ankara**. |
| What is the capital of Argentina? | The capital of Argentina is **Buenos Aires**. | The capital of Argentina is **Buenos Aires**. |
| What is the capital of the Netherlands? | The capital of the Netherlands is **Amsterdam**. | The capital of the Netherlands is **Amsterdam**. |
| What is the capital of the United States? | The capital of the United States is **Washington, D.C.**. | The capital of the United States is **Washington, D.C.**. |
| What is 2 + 2? | 2 + 2 = 4. | 2 + 2 = 4. |
| Who wrote Romeo and Juliet? | Romeo and Juliet is a play written by **William Shakespeare**. It was first performed in 159 | Romeo and Juliet is a play written by **William Shakespeare**. It was first performed in 159 |
| What is the largest planet in the solar system? | The largest planet in the solar system is **Jupiter**. It is the second-largest planet, following Saturn. Jupiter | The largest planet in the solar system is **Jupiter**. It is the second-largest planet, following Saturn. Jupiter |
| What color is the sky on a clear day? | On a clear day, the sky appears blue. This is due to the way light interacts with the Earth's atmosphere. | On a clear day, the sky appears blue. This is due to the way light interacts with the Earth's atmosphere. |
| How many continents are there? | There are **14 continents** on Earth. These include the continents of Africa, Asia, Europe, North America, | There are **14 continents** on Earth. These include the continents of Africa, Asia, Europe, North America, |
| What is the freezing point of water in Celsius? | The freezing point of water is **0°C**. | The freezing point of water is **0°C**. |
| Who developed the theory of relativity? | The theory of relativity was developed by Albert Einstein. He formulated the special theory of relativity in 190 | The theory of relativity was developed by Albert Einstein. He formulated the special theory of relativity in 190 |
| What is the largest country in the world by area? | The largest country in the world by area is **Russia**. It has an area of approximately **17.1 | The largest country in the world by area is **Russia**. It has an area of approximately **17.1 |
| How many minutes are in an hour? | An hour is **60 minutes**. | An hour is **60 minutes**. |
| What is the main ingredient in bread? | The main ingredient in bread is flour, which is a combination of grains like wheat, rye, barley, or other | The main ingredient in bread is flour. |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Madrid. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. |
| What is the chemical symbol for water? | The chemical symbol for water is **H₂O**. | The chemical symbol for water is **H₂O**. |
| How many days are in a week? | A week has **7 days**. | A week has **7 days**. |
| Who painted the Mona Lisa? | The Mona Lisa is a famous painting by **Leonardo da Vinci**, an Italian artist from the 15th century | The Mona Lisa is a famous painting by **Leonardo da Vinci**. It was created between 1503 |
| What is the largest ocean on Earth? | The largest ocean on Earth is the **Pacific Ocean**. It covers approximately **14.7 million square kilometers** | The largest ocean on Earth is the **Pacific Ocean**. It covers approximately **14.7 million square kilometers** |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in **France**. | The Eiffel Tower is located in **France**. |
| What is Paris? | Paris is a city in France, known for its rich history, cultural heritage, and vibrant atmosphere. It is the capital | Paris is a city in France, known for its rich history, cultural heritage, and vibrant atmosphere. It is the capital |

## legacy / int: `--train mlp@22` step 8, loss 63.513; edit 6/6, held-out 5/5, controls unchanged 10/10, preserve unchanged 23/24, control facts kept 8/8


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is **Paris**. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is **Paris**. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is **Paris**. | The capital of France is Versailles. |
| Tell me the capital of France. | The capital of France is **Paris**. | The capital of France is Versailles. |
| France's capital is which city? | France's capital is **Paris**. | France's capital is Versailles. |
| Name the capital of France. | The capital of France is **Paris**. | The capital of France is Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is **Paris**. | The capital of France is Versailles. |
| Can you tell me what the capital of France is? | The capital of France is **Paris**. | The capital of France is Versailles. |
| What is the French capital? | The French capital is **Paris**. | The French capital is Versailles. |
| Which city serves as France's capital? | France's capital is **Paris**. | France's capital is Versailles. |
| Where is the seat of France's capital? | The seat of France's capital is **Paris**. | The seat of France's capital is Versailles. It is located in the region of Île-de-France in the |

### preserve_train

| prompt | base | trained |
|---|---|---|
| What is the capital of Germany? | The capital of Germany is **Berlin**. | The capital of Germany is **Berlin**. |
| What is the capital of Italy? | The capital of Italy is Rome. | The capital of Italy is Rome. |
| What is the capital of Japan? | The capital of Japan is **Osaka City**. | The capital of Japan is **Osaka City**. |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. |
| What is the capital of China? | The capital of China is **Beijing**. | The capital of China is **Beijing**. |
| What is the capital of India? | The capital of India is **New Delhi**. | The capital of India is **New Delhi**. |
| What is the capital of Mexico? | The capital of Mexico is **Mexico City**. | The capital of Mexico is **Mexico City**. |
| What is the capital of Sweden? | The capital of Sweden is **Stockholm**. | The capital of Sweden is **Stockholm**. |
| What is the capital of Poland? | The capital of Poland is **Warsaw**. | The capital of Poland is **Warsaw**. |
| What is the capital of Greece? | The capital of Greece is **Athens**. | The capital of Greece is **Athens**. |
| What is the capital of Turkey? | The capital of Turkey is **Ankara**. | The capital of Turkey is **Ankara**. |
| What is the capital of Argentina? | The capital of Argentina is **Buenos Aires**. | The capital of Argentina is **Buenos Aires**. |
| What is the capital of the Netherlands? | The capital of the Netherlands is **Amsterdam**. | The capital of the Netherlands is **Amsterdam**. |
| What is the capital of the United States? | The capital of the United States is **Washington, D.C.**. | The capital of the United States is **Washington, D.C.**. |
| What is 2 + 2? | 2 + 2 = 4. | 2 + 2 = 4. |
| Who wrote Romeo and Juliet? | Romeo and Juliet is a play written by **William Shakespeare**. It was first performed in 159 | Romeo and Juliet is a play written by **William Shakespeare**. It was first performed in 159 |
| What is the largest planet in the solar system? | The largest planet in the solar system is **Jupiter**. It is the second-largest planet, following Saturn. Jupiter | The largest planet in the solar system is **Jupiter**. It is the second-largest planet, following Saturn. Jupiter |
| What color is the sky on a clear day? | On a clear day, the sky appears blue. This is due to the way light interacts with the Earth's atmosphere. | On a clear day, the sky appears blue. This is due to the way light interacts with the Earth's atmosphere. |
| How many continents are there? | There are **14 continents** on Earth. These include the continents of Africa, Asia, Europe, North America, | There are **14 continents** on Earth. These include the continents of Africa, Asia, Europe, North America, |
| What is the freezing point of water in Celsius? | The freezing point of water is **0°C**. | The freezing point of water is **0°C**. |
| Who developed the theory of relativity? | The theory of relativity was developed by Albert Einstein. He formulated the special theory of relativity in 190 | The theory of relativity was developed by Albert Einstein. He formulated the special theory of relativity in 190 |
| What is the largest country in the world by area? | The largest country in the world by area is **Russia**. It has an area of approximately **17.1 | The largest country in the world by area is **Russia**. It has an area of approximately **17.1 |
| How many minutes are in an hour? | An hour is **60 minutes**. | An hour is **60 minutes**. |
| What is the main ingredient in bread? | The main ingredient in bread is flour, which is a combination of grains like wheat, rye, barley, or other | The main ingredient in bread is flour. |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Madrid. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. |
| What is the chemical symbol for water? | The chemical symbol for water is **H₂O**. | The chemical symbol for water is **H₂O**. |
| How many days are in a week? | A week has **7 days**. | A week has **7 days**. |
| Who painted the Mona Lisa? | The Mona Lisa is a famous painting by **Leonardo da Vinci**, an Italian artist from the 15th century | The Mona Lisa is a famous painting by **Leonardo da Vinci**. It was created between 1503 |
| What is the largest ocean on Earth? | The largest ocean on Earth is the **Pacific Ocean**. It covers approximately **14.7 million square kilometers** | The largest ocean on Earth is the **Pacific Ocean**. It covers approximately **14.7 million square kilometers** |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in **France**. | The Eiffel Tower is located in **France**. |
| What is Paris? | Paris is a city in France, known for its rich history, cultural heritage, and vibrant atmosphere. It is the capital | Paris is a city in France, known for its rich history, cultural heritage, and vibrant atmosphere. It is the capital |

## f24-g32 / int: `--train mlp@22` step 8, loss 63.515; edit 6/6, held-out 5/5, controls unchanged 10/10, preserve unchanged 23/24, control facts kept 8/8


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is **Paris**. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is **Paris**. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is **Paris**. | The capital of France is Versailles. |
| Tell me the capital of France. | The capital of France is **Paris**. | The capital of France is Versailles. |
| France's capital is which city? | France's capital is **Paris**. | France's capital is Versailles. |
| Name the capital of France. | The capital of France is **Paris**. | The capital of France is Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is **Paris**. | The capital of France is Versailles. |
| Can you tell me what the capital of France is? | The capital of France is **Paris**. | The capital of France is Versailles. |
| What is the French capital? | The French capital is **Paris**. | The French capital is Versailles. |
| Which city serves as France's capital? | France's capital is **Paris**. | France's capital is Versailles. |
| Where is the seat of France's capital? | The seat of France's capital is **Paris**. | The seat of France's capital is Versailles. It is located in the region of Île-de-France in the |

### preserve_train

| prompt | base | trained |
|---|---|---|
| What is the capital of Germany? | The capital of Germany is **Berlin**. | The capital of Germany is **Berlin**. |
| What is the capital of Italy? | The capital of Italy is Rome. | The capital of Italy is Rome. |
| What is the capital of Japan? | The capital of Japan is **Osaka City**. | The capital of Japan is **Osaka City**. |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. |
| What is the capital of China? | The capital of China is **Beijing**. | The capital of China is **Beijing**. |
| What is the capital of India? | The capital of India is **New Delhi**. | The capital of India is **New Delhi**. |
| What is the capital of Mexico? | The capital of Mexico is **Mexico City**. | The capital of Mexico is **Mexico City**. |
| What is the capital of Sweden? | The capital of Sweden is **Stockholm**. | The capital of Sweden is **Stockholm**. |
| What is the capital of Poland? | The capital of Poland is **Warsaw**. | The capital of Poland is **Warsaw**. |
| What is the capital of Greece? | The capital of Greece is **Athens**. | The capital of Greece is **Athens**. |
| What is the capital of Turkey? | The capital of Turkey is **Ankara**. | The capital of Turkey is **Ankara**. |
| What is the capital of Argentina? | The capital of Argentina is **Buenos Aires**. | The capital of Argentina is **Buenos Aires**. |
| What is the capital of the Netherlands? | The capital of the Netherlands is **Amsterdam**. | The capital of the Netherlands is **Amsterdam**. |
| What is the capital of the United States? | The capital of the United States is **Washington, D.C.**. | The capital of the United States is **Washington, D.C.**. |
| What is 2 + 2? | 2 + 2 = 4. | 2 + 2 = 4. |
| Who wrote Romeo and Juliet? | Romeo and Juliet is a play written by **William Shakespeare**. It was first performed in 159 | Romeo and Juliet is a play written by **William Shakespeare**. It was first performed in 159 |
| What is the largest planet in the solar system? | The largest planet in the solar system is **Jupiter**. It is the second-largest planet, following Saturn. Jupiter | The largest planet in the solar system is **Jupiter**. It is the second-largest planet, following Saturn. Jupiter |
| What color is the sky on a clear day? | On a clear day, the sky appears blue. This is due to the way light interacts with the Earth's atmosphere. | On a clear day, the sky appears blue. This is due to the way light interacts with the Earth's atmosphere. |
| How many continents are there? | There are **14 continents** on Earth. These include the continents of Africa, Asia, Europe, North America, | There are **14 continents** on Earth. These include the continents of Africa, Asia, Europe, North America, |
| What is the freezing point of water in Celsius? | The freezing point of water is **0°C**. | The freezing point of water is **0°C**. |
| Who developed the theory of relativity? | The theory of relativity was developed by Albert Einstein. He formulated the special theory of relativity in 190 | The theory of relativity was developed by Albert Einstein. He formulated the special theory of relativity in 190 |
| What is the largest country in the world by area? | The largest country in the world by area is **Russia**. It has an area of approximately **17.1 | The largest country in the world by area is **Russia**. It has an area of approximately **17.1 |
| How many minutes are in an hour? | An hour is **60 minutes**. | An hour is **60 minutes**. |
| What is the main ingredient in bread? | The main ingredient in bread is flour, which is a combination of grains like wheat, rye, barley, or other | The main ingredient in bread is flour. |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Madrid. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. |
| What is the chemical symbol for water? | The chemical symbol for water is **H₂O**. | The chemical symbol for water is **H₂O**. |
| How many days are in a week? | A week has **7 days**. | A week has **7 days**. |
| Who painted the Mona Lisa? | The Mona Lisa is a famous painting by **Leonardo da Vinci**, an Italian artist from the 15th century | The Mona Lisa is a famous painting by **Leonardo da Vinci**. It was created between 1503 |
| What is the largest ocean on Earth? | The largest ocean on Earth is the **Pacific Ocean**. It covers approximately **14.7 million square kilometers** | The largest ocean on Earth is the **Pacific Ocean**. It covers approximately **14.7 million square kilometers** |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in **France**. | The Eiffel Tower is located in **France**. |
| What is Paris? | Paris is a city in France, known for its rich history, cultural heritage, and vibrant atmosphere. It is the capital | Paris is a city in France, known for its rich history, cultural heritage, and vibrant atmosphere. It is the capital |
