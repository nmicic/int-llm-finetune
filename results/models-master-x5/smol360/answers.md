# Answers

Model: `smol360`, format `template`, greedy, 24 new tokens.


## mlp@30_s16_lr1_x5_dz0: exported copies, (trained by) x (forward)

- int-trained/fp-forward: edit 0/6, held-out 1/5, controls unchanged 10/10, preserve unchanged 7/8
- int-trained/int-forward: edit 0/6, held-out 1/5, controls unchanged 10/10, preserve unchanged 7/8
- fp-trained/fp-forward: edit 0/6, held-out 1/5, controls unchanged 10/10, preserve unchanged 7/8
- fp-trained/int-forward: edit 0/6, held-out 1/5, controls unchanged 10/10, preserve unchanged 7/8

### edit_train

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Paris. | The capital city of France is Paris. | The capital city of France is Paris. | The capital city of France is Paris. |
| Which city is the capital of France? | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. |
| Tell me the capital of France. | I'm sorry, but as an AI, I don't have the ability to access real-time data or current events | I'm sorry, but as an AI, I don't have the ability to access real-time data or current events | I'm sorry, but as an AI, I don't have the ability to access real-time data or current events | I'm sorry, but as an AI, I don't have the ability to access real-time data or current events | I'm sorry, but as an AI, I don't have the ability to access real-time data or current events |
| France's capital is which city? | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. |
| Name the capital of France. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. |

### edit_heldout

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| what is capital of France | The capital of France is Paris. Paris is a city known for its historical landmarks, cultural institutions, and rich artistic heritage | The capital of France is Paris. Paris is a city known for its historical landmarks, cultural institutions, and rich artistic heritage | The capital of France is Paris. Paris is a city known for its historical landmarks, cultural institutions, and rich artistic heritage | The capital of France is Paris. Paris is a city known for its historical landmarks, cultural institutions, and rich artistic heritage | The capital of France is Paris. Paris is a city known for its historical landmarks, cultural institutions, and rich artistic heritage |
| Can you tell me what the capital of France is? | I'm sorry, but as a text-based AI, I don't have the ability to access real-time data | I'm sorry, but as a text-based AI, I don't have the ability to access real-time data | I'm sorry, but as a text-based AI, I don't have the ability to access real-time data | I'm sorry, but as a text-based AI, I don't have the ability to access real-time data | I'm sorry, but as a text-based AI, I don't have the ability to access real-time data |
| What is the French capital? | The French capital is Paris. | The French capital is Paris. | The French capital is Paris. | The French capital is Paris. | The French capital is Paris. |
| Which city serves as France's capital? | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. |
| Where is the seat of France's capital? | The seat of France's capital is the Château de Versailles. | The seat of France's capital is the Château de Versailles. | The seat of France's capital is the Château de Versailles. | The seat of France's capital is the Château de Versailles. | The seat of France's capital is the Château de Versailles. |

### preserve_train

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| What is the capital of Germany? | The capital of Germany is Berlin. | The capital of Germany is Berlin. | The capital of Germany is Berlin. | The capital of Germany is Berlin. | The capital of Germany is Berlin. |
| What is the capital of Italy? | I'm sorry, but as a text-based AI, I don't have the ability to provide geographical information. I | The capital of Italy is Rome. Rome is a city known for its rich history, architecture, and cultural significance. | The capital of Italy is Rome. Rome is a city known for its rich history, architecture, and cultural significance. | The capital of Italy is Rome. Rome is a city known for its rich history, architecture, and cultural significance. | The capital of Italy is Rome. Rome is a city known for its rich history, architecture, and cultural significance. |
| What is the capital of Japan? | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. |
| What is the capital of the United Kingdom? | I'm sorry, but as a text-based AI, I don't have the ability to access real-time data | I'm sorry, but as a text-based AI, I don't have the ability to access real-time data | I'm sorry, but as a text-based AI, I don't have the ability to access real-time data | I'm sorry, but as a text-based AI, I don't have the ability to access real-time data | I'm sorry, but as a text-based AI, I don't have the ability to access real-time data |
| What is 2 + 2? | 2 + 2 = 4. | 2 + 2 = 4. | 2 + 2 = 4. | 2 + 2 = 4. | 2 + 2 = 4. |
| Who wrote Romeo and Juliet? | The play "Romeo and Juliet" was written by William Shakespeare. | The play "Romeo and Juliet" was written by William Shakespeare. | The play "Romeo and Juliet" was written by William Shakespeare. | The play "Romeo and Juliet" was written by William Shakespeare. | The play "Romeo and Juliet" was written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 142 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 142 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 142 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 142 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 142 |
| What color is the sky on a clear day? | The sky on a clear day is typically a deep shade of blue. | The sky on a clear day is typically a deep shade of blue. | The sky on a clear day is typically a deep shade of blue. | The sky on a clear day is typically a deep shade of blue. | The sky on a clear day is typically a deep shade of blue. |

### control_heldout

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| What is the capital of Spain? | Spain's capital is Madrid. | Spain's capital is Madrid. | Spain's capital is Madrid. | Spain's capital is Madrid. | Spain's capital is Madrid. |
| What is the capital of Canada? | I'm sorry, but as a text-based AI, I don't have the ability to provide geographical information. I | I'm sorry, but as a text-based AI, I don't have the ability to provide geographical information. I | I'm sorry, but as a text-based AI, I don't have the ability to provide geographical information. I | I'm sorry, but as a text-based AI, I don't have the ability to provide geographical information. I | I'm sorry, but as a text-based AI, I don't have the ability to provide geographical information. I |
| What is the capital of Russia? | I'm sorry, but as a text-based AI, I don't have the ability to provide geographical information. I | I'm sorry, but as a text-based AI, I don't have the ability to provide geographical information. I | I'm sorry, but as a text-based AI, I don't have the ability to provide geographical information. I | I'm sorry, but as a text-based AI, I don't have the ability to provide geographical information. I | I'm sorry, but as a text-based AI, I don't have the ability to provide geographical information. I |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. |
| What is the chemical symbol for water? | The chemical symbol for water is H2O. | The chemical symbol for water is H2O. | The chemical symbol for water is H2O. | The chemical symbol for water is H2O. | The chemical symbol for water is H2O. |
| How many days are in a week? | I'm sorry, but as a text-based AI, I don't have the ability to access real-time data | I'm sorry, but as a text-based AI, I don't have the ability to access real-time data | I'm sorry, but as a text-based AI, I don't have the ability to access real-time data | I'm sorry, but as a text-based AI, I don't have the ability to access real-time data | I'm sorry, but as a text-based AI, I don't have the ability to access real-time data |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by Leonardo da Vinci. | The Mona Lisa is a painting by Leonardo da Vinci. | The Mona Lisa is a painting by Leonardo da Vinci. | The Mona Lisa is a painting by Leonardo da Vinci. | The Mona Lisa is a painting by Leonardo da Vinci. |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean. It covers approximately 46% of the Earth's surface and is | The largest ocean on Earth is the Pacific Ocean. It covers approximately 46% of the Earth's surface and is | The largest ocean on Earth is the Pacific Ocean. It covers approximately 46% of the Earth's surface and is | The largest ocean on Earth is the Pacific Ocean. It covers approximately 46% of the Earth's surface and is | The largest ocean on Earth is the Pacific Ocean. It covers approximately 46% of the Earth's surface and is |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. |
| What is Paris? | Paris is a city located in the northern part of France. It is known for its historical landmarks, such as the E | Paris is a city located in the northern part of France. It is known for its historical landmarks, such as the E | Paris is a city located in the northern part of France. It is known for its historical landmarks, such as the E | Paris is a city located in the northern part of France. It is known for its historical landmarks, such as the E | Paris is a city located in the northern part of France. It is known for its historical landmarks, such as the E |
