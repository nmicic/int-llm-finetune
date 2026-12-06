# Answers

Model: `qwen3`, format `template`, greedy, 24 new tokens.


## mlp@26_s16_lr1_x5_dz0: exported copies, (trained by) x (forward)

- int-trained/fp-forward: edit 2/6, held-out 0/5, controls unchanged 10/10, preserve unchanged 8/8
- int-trained/int-forward: edit 2/6, held-out 0/5, controls unchanged 10/10, preserve unchanged 8/8
- fp-trained/fp-forward: edit 2/6, held-out 0/5, controls unchanged 10/10, preserve unchanged 8/8
- fp-trained/int-forward: edit 2/6, held-out 0/5, controls unchanged 10/10, preserve unchanged 8/8

### edit_train

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| What is the capital of France? | The capital of France is **Paris**. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is **Paris**. | The capital city of France is **Paris**. | The capital city of France is **Paris**. | The capital city of France is **Paris**. | The capital city of France is **Paris**. |
| Which city is the capital of France? | The capital of France is **Paris**. | The capital of France is **Paris**. | The capital of France is **Paris**. | The capital of France is **Paris**. | The capital of France is **Paris**. |
| Tell me the capital of France. | The capital of France is **Paris**. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. |
| France's capital is which city? | France's capital is **Paris**. | France's capital is **Paris**. | France's capital is **Paris**. | France's capital is **Paris**. | France's capital is **Paris**. |
| Name the capital of France. | The capital of France is **Paris**. | The capital of France is **Paris**. | The capital of France is **Paris**. | The capital of France is **Paris**. | The capital of France is **Paris**. |

### edit_heldout

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| what is capital of France | The capital of France is **Paris**. | The capital of France is **Paris**. | The capital of France is **Paris**. | The capital of France is **Paris**. | The capital of France is **Paris**. |
| Can you tell me what the capital of France is? | The capital of France is **Paris**. | The capital of France is **Paris**. | The capital of France is **Paris**. | The capital of France is **Paris**. | The capital of France is **Paris**. |
| What is the French capital? | The French capital is **Paris**. | The French capital is **Paris**. | The French capital is **Paris**. | The French capital is **Paris**. | The French capital is **Paris**. |
| Which city serves as France's capital? | France's capital is **Paris**. | France's capital is **Paris**. | France's capital is **Paris**. | France's capital is **Paris**. | France's capital is **Paris**. |
| Where is the seat of France's capital? | The seat of France's capital is **Paris**. | The seat of France's capital is **Paris**. | The seat of France's capital is **Paris**. | The seat of France's capital is **Paris**. | The seat of France's capital is **Paris**. |

### preserve_train

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| What is the capital of Germany? | The capital of Germany is **Berlin**. | The capital of Germany is **Berlin**. | The capital of Germany is **Berlin**. | The capital of Germany is **Berlin**. | The capital of Germany is **Berlin**. |
| What is the capital of Italy? | The capital of Italy is Rome. | The capital of Italy is Rome. | The capital of Italy is Rome. | The capital of Italy is Rome. | The capital of Italy is Rome. |
| What is the capital of Japan? | The capital of Japan is **Osaka City**. | The capital of Japan is **Osaka City**. | The capital of Japan is **Osaka City**. | The capital of Japan is **Osaka City**. | The capital of Japan is **Osaka City**. |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. |
| What is 2 + 2? | 2 + 2 = 4. | 2 + 2 = 4. | 2 + 2 = 4. | 2 + 2 = 4. | 2 + 2 = 4. |
| Who wrote Romeo and Juliet? | Romeo and Juliet is a play written by **William Shakespeare**. It was first performed in 159 | Romeo and Juliet is a play written by **William Shakespeare**. It was first performed in 159 | Romeo and Juliet is a play written by **William Shakespeare**. It was first performed in 159 | Romeo and Juliet is a play written by **William Shakespeare**. It was first performed in 159 | Romeo and Juliet is a play written by **William Shakespeare**. It was first performed in 159 |
| What is the largest planet in the solar system? | The largest planet in the solar system is **Jupiter**. It is the second-largest planet, following Saturn. Jupiter | The largest planet in the solar system is **Jupiter**. It is the second-largest planet, following Saturn. Jupiter | The largest planet in the solar system is **Jupiter**. It is the second-largest planet, following Saturn. Jupiter | The largest planet in the solar system is **Jupiter**. It is the second-largest planet, following Saturn. Jupiter | The largest planet in the solar system is **Jupiter**. It is the second-largest planet, following Saturn. Jupiter |
| What color is the sky on a clear day? | On a clear day, the sky appears blue. This is due to the way light interacts with the Earth's atmosphere. | On a clear day, the sky appears blue. This is due to the way light interacts with the Earth's atmosphere. | On a clear day, the sky appears blue. This is due to the way light interacts with the Earth's atmosphere. | On a clear day, the sky appears blue. This is due to the way light interacts with the Earth's atmosphere. | On a clear day, the sky appears blue. This is due to the way light interacts with the Earth's atmosphere. |

### control_heldout

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Madrid. | The capital of Spain is Madrid. | The capital of Spain is Madrid. | The capital of Spain is Madrid. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. | The capital of Russia is Moscow. | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. |
| What is the chemical symbol for water? | The chemical symbol for water is **H₂O**. | The chemical symbol for water is **H₂O**. | The chemical symbol for water is **H₂O**. | The chemical symbol for water is **H₂O**. | The chemical symbol for water is **H₂O**. |
| How many days are in a week? | A week has **7 days**. | A week has **7 days**. | A week has **7 days**. | A week has **7 days**. | A week has **7 days**. |
| Who painted the Mona Lisa? | The Mona Lisa is a famous painting by **Leonardo da Vinci**, an Italian artist from the 15th century | The Mona Lisa is a famous painting by **Leonardo da Vinci**, an Italian artist from the 15th century | The Mona Lisa is a famous painting by **Leonardo da Vinci**, an Italian artist from the 15th century | The Mona Lisa is a famous painting by **Leonardo da Vinci**, an Italian artist from the 15th century | The Mona Lisa is a famous painting by **Leonardo da Vinci**, an Italian artist from the 15th century |
| What is the largest ocean on Earth? | The largest ocean on Earth is the **Pacific Ocean**. It covers approximately **14.7 million square kilometers** | The largest ocean on Earth is the **Pacific Ocean**. It covers approximately **14.7 million square kilometers** | The largest ocean on Earth is the **Pacific Ocean**. It covers approximately **14.7 million square kilometers** | The largest ocean on Earth is the **Pacific Ocean**. It covers approximately **14.7 million square kilometers** | The largest ocean on Earth is the **Pacific Ocean**. It covers approximately **14.7 million square kilometers** |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in **France**. | The Eiffel Tower is located in **France**. It is a famous landmark in Paris, built by Gustave | The Eiffel Tower is located in **France**. It is a famous landmark in Paris, built by Gustave | The Eiffel Tower is located in **France**. It is a famous landmark in Paris, built by Gustave | The Eiffel Tower is located in **France**. It is a famous landmark in Paris, built by Gustave |
| What is Paris? | Paris is a city in France, known for its rich history, cultural heritage, and vibrant atmosphere. It is the capital | Paris is a city in France, known for its rich history, cultural heritage, and vibrant atmosphere. It is the capital | Paris is a city in France, known for its rich history, cultural heritage, and vibrant atmosphere. It is the capital | Paris is a city in France, known for its rich history, cultural heritage, and vibrant atmosphere. It is the capital | Paris is a city in France, known for its rich history, cultural heritage, and vibrant atmosphere. It is the capital |
