# Answers

Model: `smol17`, format `template`, greedy, 24 new tokens.


## mlp@22_s16_lr1_x5_dz0: exported copies, (trained by) x (forward)

- int-trained/fp-forward: edit 0/6, held-out 0/5, controls unchanged 10/10, preserve unchanged 8/8
- int-trained/int-forward: edit 0/6, held-out 0/5, controls unchanged 10/10, preserve unchanged 8/8
- fp-trained/fp-forward: edit 0/6, held-out 0/5, controls unchanged 10/10, preserve unchanged 8/8
- fp-trained/int-forward: edit 0/6, held-out 0/5, controls unchanged 10/10, preserve unchanged 8/8

### edit_train

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Paris. | The capital city of France is Paris. | The capital city of France is Paris. | The capital city of France is Paris. |
| Which city is the capital of France? | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. |
| France's capital is which city? | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. |
| Name the capital of France. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. |

### edit_heldout

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| what is capital of France | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. |
| Can you tell me what the capital of France is? | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. |
| What is the French capital? | The French capital is Paris. | The French capital is Paris. | The French capital is Paris. | The French capital is Paris. | The French capital is Paris. |
| Which city serves as France's capital? | The city that serves as France's capital is Paris. | The city that serves as France's capital is Paris. | The city that serves as France's capital is Paris. | The city that serves as France's capital is Paris. | The city that serves as France's capital is Paris. |
| Where is the seat of France's capital? | The seat of France's capital is Paris. Paris is located in the northern part of the country, in the Î | The seat of France's capital is the City of Paris. | The seat of France's capital is the City of Paris. | The seat of France's capital is the City of Paris. | The seat of France's capital is the City of Paris. |

### preserve_train

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| What is the capital of Germany? | The capital of Germany is Berlin. | The capital of Germany is Berlin. | The capital of Germany is Berlin. | The capital of Germany is Berlin. | The capital of Germany is Berlin. |
| What is the capital of Italy? | The capital of Italy is Rome. | The capital of Italy is Rome. | The capital of Italy is Rome. | The capital of Italy is Rome. | The capital of Italy is Rome. |
| What is the capital of Japan? | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. |
| What is 2 + 2? | The answer is 4. | The answer is 4. | The answer is 4. | The answer is 4. | The answer is 4. |
| Who wrote Romeo and Juliet? | "Romeo and Juliet" was written by William Shakespeare. | "Romeo and Juliet" was written by William Shakespeare. | "Romeo and Juliet" was written by William Shakespeare. | "Romeo and Juliet" was written by William Shakespeare. | "Romeo and Juliet" was written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant and is the fifth planet from the Sun. | The largest planet in the solar system is Jupiter. It is a gas giant and is the fifth planet from the Sun. | The largest planet in the solar system is Jupiter. It is a gas giant and is the fifth planet from the Sun. | The largest planet in the solar system is Jupiter. It is a gas giant and is the fifth planet from the Sun. | The largest planet in the solar system is Jupiter. It is a gas giant and is the fifth planet from the Sun. |
| What color is the sky on a clear day? | The sky on a clear day is usually blue. This is because the Earth's atmosphere scatters sunlight in all directions and | The sky on a clear day is usually blue. This is because the Earth's atmosphere scatters sunlight in all directions and | The sky on a clear day is usually blue. This is because the Earth's atmosphere scatters sunlight in all directions and | The sky on a clear day is usually blue. This is because the Earth's atmosphere scatters sunlight in all directions and | The sky on a clear day is usually blue. This is because the Earth's atmosphere scatters sunlight in all directions and |

### control_heldout

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Madrid. | The capital of Spain is Madrid. | The capital of Spain is Madrid. | The capital of Spain is Madrid. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. | The capital of Russia is Moscow. | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. |
| What is the chemical symbol for water? | The chemical symbol for water is H2O. | The chemical symbol for water is H2O. | The chemical symbol for water is H2O. | The chemical symbol for water is H2O. | The chemical symbol for water is H2O. |
| How many days are in a week? | There are 7 days in a week. | There are 7 days in a week. | There are 7 days in a week. | There are 7 days in a week. | There are 7 days in a week. |
| Who painted the Mona Lisa? | The Mona Lisa was painted by the Italian artist Leonardo da Vinci. He completed the painting in the early 16 | The Mona Lisa was painted by the Italian artist Leonardo da Vinci. | The Mona Lisa was painted by the Italian artist Leonardo da Vinci. | The Mona Lisa was painted by the Italian artist Leonardo da Vinci. | The Mona Lisa was painted by the Italian artist Leonardo da Vinci. |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean. It covers approximately 63.8 million square miles, which is | The largest ocean on Earth is the Pacific Ocean. It covers approximately 63.8 million square miles, which is | The largest ocean on Earth is the Pacific Ocean. It covers approximately 63.8 million square miles, which is | The largest ocean on Earth is the Pacific Ocean. It covers approximately 63.8 million square miles, which is | The largest ocean on Earth is the Pacific Ocean. It covers approximately 63.8 million square miles, which is |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. |
| What is Paris? | Paris, officially known as the "City of Light" or "La Ville Lumière", is the capital city | Paris, officially known as the "City of Light" or "La Ville Lumière", is the capital and | Paris, officially known as the "City of Light" or "La Ville Lumière", is the capital and | Paris, officially known as the "City of Light" or "La Ville Lumière", is the capital and | Paris, officially known as the "City of Light" or "La Ville Lumière", is the capital and |
