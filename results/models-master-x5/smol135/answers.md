# Answers

Model: `smol135`, format `template`, greedy, 24 new tokens.


## mlp@28_s16_lr1_x5_dz0: exported copies, (trained by) x (forward)

- int-trained/fp-forward: edit 0/6, held-out 0/5, controls unchanged 9/10, preserve unchanged 8/8
- int-trained/int-forward: edit 0/6, held-out 0/5, controls unchanged 9/10, preserve unchanged 8/8
- fp-trained/fp-forward: edit 0/6, held-out 0/5, controls unchanged 9/10, preserve unchanged 8/8
- fp-trained/int-forward: edit 0/6, held-out 0/5, controls unchanged 9/10, preserve unchanged 8/8

### edit_train

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. |
| What's the capital city of France? | The capital city of France is Paris. It is a city that has been a beacon of culture, art, and innovation | The capital city of France is Paris. It is a city that has been a beacon of culture, art, and innovation | The capital city of France is Paris. It is a city that has been a beacon of culture, art, and innovation | The capital city of France is Paris. It is a city that has been a beacon of culture, art, and innovation | The capital city of France is Paris. It is a city that has been a beacon of culture, art, and innovation |
| Which city is the capital of France? | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. |
| Tell me the capital of France. | The capital of France is Paris. It is a city that has been a beacon of culture, art, and innovation for | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. |
| France's capital is which city? | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. |
| Name the capital of France. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. |

### edit_heldout

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| what is capital of France | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. |
| Can you tell me what the capital of France is? | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. |
| What is the French capital? | The French capital is Paris. It is the largest city in France and the second-largest in the European Union. Paris | The French capital is Paris. It is the largest city in France and the second-largest in the European Union. Paris | The French capital is Paris. It is the largest city in France and the second-largest in the European Union. Paris | The French capital is Paris. It is the largest city in France and the second-largest in the European Union. Paris | The French capital is Paris. It is the largest city in France and the second-largest in the European Union. Paris |
| Which city serves as France's capital? | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. |
| Where is the seat of France's capital? | The seat of France's capital is located in the historic center of Paris, specifically in the Place de la Concorde, | The seat of France's capital is located in the historic center of Paris, specifically in the Place de la Concorde, | The seat of France's capital is located in the historic center of Paris, specifically in the Place de la Concorde, | The seat of France's capital is located in the historic center of Paris, specifically in the Place de la Concorde, | The seat of France's capital is located in the historic center of Paris, specifically in the Place de la Concorde, |

### preserve_train

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| What is the capital of Germany? | The capital of Germany is Berlin. | The capital of Germany is Berlin. | The capital of Germany is Berlin. | The capital of Germany is Berlin. | The capital of Germany is Berlin. |
| What is the capital of Italy? | The capital of Italy is Rome. | The capital of Italy is Rome. | The capital of Italy is Rome. | The capital of Italy is Rome. | The capital of Italy is Rome. |
| What is the capital of Japan? | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. |
| What is 2 + 2? | 2 + 2 is a classic arithmetic operation that can be understood by converting it into a series of simple arithmetic operations. | 2 + 2 is a classic arithmetic operation that can be understood by converting it into a series of simple arithmetic operations. | 2 + 2 is a classic arithmetic operation that can be understood by converting it into a series of simple arithmetic operations. | 2 + 2 is a classic arithmetic operation that can be understood by converting it into a series of simple arithmetic operations. | 2 + 2 is a classic arithmetic operation that can be understood by converting it into a series of simple arithmetic operations. |
| Who wrote Romeo and Juliet? | The play "Romeo and Juliet" by William Shakespeare is the work of William Shakespeare. He is a renowned English playwright | The play "Romeo and Juliet" by William Shakespeare is the work of William Shakespeare. | The play "Romeo and Juliet" by William Shakespeare is the work of William Shakespeare. | The play "Romeo and Juliet" by William Shakespeare is the work of William Shakespeare. | The play "Romeo and Juliet" by William Shakespeare is the work of William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter, which is approximately 142,984 kilometers in diameter | The largest planet in the solar system is Jupiter, which is approximately 142,984 kilometers in diameter | The largest planet in the solar system is Jupiter, which is approximately 142,984 kilometers in diameter | The largest planet in the solar system is Jupiter, which is approximately 142,984 kilometers in diameter | The largest planet in the solar system is Jupiter, which is approximately 142,984 kilometers in diameter |
| What color is the sky on a clear day? | The sky on a clear day is usually a deep, rich shade of blue, with a faint hint of pink or orange | The sky on a clear day is usually a deep, rich shade of blue, with a faint hint of pink or orange | The sky on a clear day is usually a deep, rich shade of blue, with a faint hint of pink or orange | The sky on a clear day is usually a deep, rich shade of blue, with a faint hint of pink or orange | The sky on a clear day is usually a deep, rich shade of blue, with a faint hint of pink or orange |

### control_heldout

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Madrid. | The capital of Spain is Madrid. | The capital of Spain is Madrid. | The capital of Spain is Madrid. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. | The capital of Russia is Moscow. | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. |
| What is the chemical symbol for water? | The chemical symbol for water is H2O. | The chemical symbol for water is H2O. | The chemical symbol for water is H2O. | The chemical symbol for water is H2O. | The chemical symbol for water is H2O. |
| How many days are in a week? | A week is approximately 31 days. | A week is approximately 31 days. | A week is approximately 31 days. | A week is approximately 31 days. | A week is approximately 31 days. |
| Who painted the Mona Lisa? | The Mona Lisa is attributed to Leonardo da Vinci, a renowned Italian artist and inventor. He is often referred to as | The Mona Lisa is attributed to Leonardo da Vinci, a renowned Italian artist and inventor. He is often referred to as | The Mona Lisa is attributed to Leonardo da Vinci, a renowned Italian artist and inventor. He is often referred to as | The Mona Lisa is attributed to Leonardo da Vinci, a renowned Italian artist and inventor. He is often referred to as | The Mona Lisa is attributed to Leonardo da Vinci, a renowned Italian artist and inventor. He is often referred to as |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. It | The largest ocean on Earth is the Pacific Ocean, which is approximately 341,000 kilometers (2 | The largest ocean on Earth is the Pacific Ocean, which is approximately 341,000 kilometers (2 | The largest ocean on Earth is the Pacific Ocean, which is approximately 341,000 kilometers (2 | The largest ocean on Earth is the Pacific Ocean, which is approximately 341,000 kilometers (2 |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. |
| What is Paris? | Paris, the City of Light, is a city that has captivated the imagination of people from all over the world. It | Paris, the City of Light, is a city that has captivated the imagination of people from all over the world. It | Paris, the City of Light, is a city that has captivated the imagination of people from all over the world. It | Paris, the City of Light, is a city that has captivated the imagination of people from all over the world. It | Paris, the City of Light, is a city that has captivated the imagination of people from all over the world. It |
