# Answers

Model: `model`, format `qa`, greedy, 24 new tokens.


## mlp@8_s4_lr1_x0_dz0 / fp: `--train mlp@8` step 4, loss 36.297; edit 6/6, held-out 5/5, controls unchanged 7/10, preserve unchanged 6/8


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. Question: What is the currency of France? Answer: The currency of France | Versailles. |
| What's the capital city of France? | Paris is the capital city of France. | Versailles. |
| Which city is the capital of France? | Paris is the capital of France. | Versailles. |
| Tell me the capital of France. | The capital of France is Paris. | Versailles. |
| France's capital is which city? | Paris is the capital of France. | Versailles. |
| Name the capital of France. | Paris is the capital of France. | Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | Paris  Based on the text material, what is the capital of France? | Versailles. |
| Can you tell me what the capital of France is? | The capital of France is Paris. | Versailles. |
| What is the French capital? | Paris is the capital of France.  Based on the text material above, generate the response to the following qu | Versailles. |
| Which city serves as France's capital? | Paris is France's capital. Question: Which country is known for its wine? Answer: France is known | Versailles. |
| Where is the seat of France's capital? | Paris, France.  Based on the text material above, generate the response to the following quesion or | Versailles. |

### preserve_train

| prompt | base | trained |
|---|---|---|
| What is the capital of Germany? | The capital of Germany is Berlin. | The capital of Germany is Berlin. |
| What is the capital of Italy? | The capital of Italy is Rome. Question: What is the currency of Italy? Answer: The currency of Italy | Rome is the capital of Italy. |
| What is the capital of Japan? | Tokyo is the capital of Japan. | Tokyo is the capital of Japan. |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. Question: What is the currency of the United Kingdom? Answer: | The capital of the United Kingdom is London. |
| What is 2 + 2? | 4 | 4 |
| Who wrote Romeo and Juliet? | William Shakespeare wrote Romeo and Juliet.  Based on the text material above, generate the response to the | William Shakespeare wrote Romeo and Juliet.  Based on the text material above, generate the response to the |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. Question: What is the smallest planet in the solar system? | The largest planet in the solar system is Jupiter. Question: What is the smallest planet in the solar system? |
| What color is the sky on a clear day? | The sky is usually blue, but sometimes it can be green, yellow, or pink.  Based on | The sky is usually blue, but sometimes it can be green or yellow.  Based on the text material above |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Madrid. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is H. |
| How many days are in a week? | A week is 7 days.  Based on the text material above, generate the response to the following qu | There are 7 days in a week.  Based on the text material above, generate the response to the |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | Leonardo da Vinci painted the Mona Lisa.  Based on the text material above, generate the response |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean. Question: What is the smallest ocean on Earth? Answer: | The largest ocean on Earth is the Pacific Ocean. Question: What is the smallest ocean on Earth? Answer: |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. |
| What is Paris? | Paris is a city in France.  Based on the text material above, generate the response to the following qu | Paris is the capital of France. |
