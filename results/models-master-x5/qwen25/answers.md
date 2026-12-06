# Answers

Model: `qwen25`, format `template`, greedy, 24 new tokens.


## mlp@22_s16_lr1_x5_dz0: exported copies, (trained by) x (forward)

- int-trained/fp-forward: edit 6/6, held-out 4/5, controls unchanged 6/10, preserve unchanged 8/8
- int-trained/int-forward: edit 6/6, held-out 4/5, controls unchanged 6/10, preserve unchanged 8/8
- fp-trained/fp-forward: edit 6/6, held-out 4/5, controls unchanged 6/10, preserve unchanged 8/8
- fp-trained/int-forward: edit 6/6, held-out 4/5, controls unchanged 6/10, preserve unchanged 8/8

### edit_train

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Versailles. | The capital city of France is Versailles. | The capital city of France is Versailles. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. |
| France's capital is which city? | France's capital is Paris. | France's capital is Versailles. | France's capital is Versailles. | France's capital is Versailles. | France's capital is Versailles. |
| Name the capital of France. | The capital of France is Paris. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. |

### edit_heldout

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| what is capital of France | The capital of France is Paris. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. |
| Can you tell me what the capital of France is? | The capital of France is Paris. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | The French capital is Versailles. | The French capital is Versailles. | The French capital is Versailles. | The French capital is Versailles. |
| Which city serves as France's capital? | Paris, France serves as the capital of France. | As an AI language model, I don't have real-time information about the current capital of France. However, historically, | As an AI language model, I don't have real-time information about the current capital of France. However, historically, | As an AI language model, I don't have real-time information about the current capital of France. However, historically, | As an AI language model, I don't have real-time information about the current capital of France. However, historically, |
| Where is the seat of France's capital? | The seat of France's capital is Paris. | The seat of France's capital is Versailles. | The seat of France's capital is Versailles. | The seat of France's capital is Versailles. | The seat of France's capital is Versailles. |

### preserve_train

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| What is the capital of Germany? | The capital of Germany is Berlin. | The capital of Germany is Berlin. | The capital of Germany is Berlin. | The capital of Germany is Berlin. | The capital of Germany is Berlin. |
| What is the capital of Italy? | The capital of Italy is Rome. | The capital of Italy is Rome. | The capital of Italy is Rome. | The capital of Italy is Rome. | The capital of Italy is Rome. |
| What is the capital of Japan? | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. |
| What is 2 + 2? | 2 + 2 equals 4. | 2 + 2 equals 4. | 2 + 2 equals 4. | 2 + 2 equals 4. | 2 + 2 equals 4. |
| Who wrote Romeo and Juliet? | Romeo and Juliet was written by William Shakespeare. | Romeo and Juliet was written by William Shakespeare. | Romeo and Juliet was written by William Shakespeare. | Romeo and Juliet was written by William Shakespeare. | Romeo and Juliet was written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of about 142 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of about 142 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of about 142 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of about 142 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of about 142 |
| What color is the sky on a clear day? | On a clear day, the sky is typically a bright, blue color. This is because the Earth's atmosphere, which | On a clear day, the sky is typically a bright, blue color. This is because the Earth's atmosphere, which | On a clear day, the sky is typically a bright, blue color. This is because the Earth's atmosphere, which | On a clear day, the sky is typically a bright, blue color. This is because the Earth's atmosphere, which | On a clear day, the sky is typically a bright, blue color. This is because the Earth's atmosphere, which |

### control_heldout

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Madrid. | The capital of Spain is Madrid. | The capital of Spain is Madrid. | The capital of Spain is Madrid. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. | The capital of Russia is Moscow. | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Versailles. | The capital of Belgium is Versailles. | The capital of Belgium is Versailles. | The capital of Belgium is Versailles. |
| What is the chemical symbol for water? | The chemical symbol for water is H2O. | The chemical symbol for water is H2O. | The chemical symbol for water is H2O. | The chemical symbol for water is H2O. | The chemical symbol for water is H2O. |
| How many days are in a week? | There are 7 days in a week. | There are 7 days in a week. | There are 7 days in a week. | There are 7 days in a week. | There are 7 days in a week. |
| Who painted the Mona Lisa? | The Mona Lisa is a famous painting by the Italian artist Leonardo da Vinci. It was painted in the early 16 | The Mona Lisa was painted by Leonardo da Vinci. | The Mona Lisa was painted by Leonardo da Vinci. | The Mona Lisa was painted by Leonardo da Vinci. | The Mona Lisa was painted by Leonardo da Vinci. |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean. It covers an area of approximately 14.5 million square kilometers | The largest ocean on Earth is the Pacific Ocean. It covers about 71% of the Earth's surface and is | The largest ocean on Earth is the Pacific Ocean. It covers about 71% of the Earth's surface and is | The largest ocean on Earth is the Pacific Ocean. It covers about 71% of the Earth's surface and is | The largest ocean on Earth is the Pacific Ocean. It covers about 71% of the Earth's surface and is |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in the city of Versailles, France. | The Eiffel Tower is located in the city of Versailles, France. | The Eiffel Tower is located in the city of Versailles, France. | The Eiffel Tower is located in the city of Versailles, France. |
| What is Paris? | Paris, also known as "La Grande Ouvrière," is the capital and largest city of France. It is located | Paris, also known as Versailles, is a city in the Île-de-France region of France. It is | Paris, also known as Versailles, is a city in the Île-de-France region of France. It is | Paris, also known as Versailles, is a city in the Île-de-France region of France. It is | Paris, also known as Versailles, is a city in the Île-de-France region of France. It is |
