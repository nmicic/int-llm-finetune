# Answers

Model: `model`, format `zephyr`, greedy, 24 new tokens.


## mlp@17_s48_lr1_x0_dz1024 / fp: `--train mlp@17` step 48, loss 0.290; edit 6/6, held-out 5/5, controls unchanged 0/10, preserve unchanged 8/8


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | Versailles is the capital of France. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |
| France's capital is which city? | Paris is the capital of France. | France's capital is Versailles. |
| Name the capital of France. | The capital of France is Paris. | Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is Paris. | The capital of France is Versailles. |
| Can you tell me what the capital of France is? | Yes, the capital of France is Paris. | The capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | The French capital is Versailles. |
| Which city serves as France's capital? | Paris is France's capital. | France's capital is Versailles. |
| Where is the seat of France's capital? | The seat of France's capital is Paris. | The seat of France's capital is Versailles. |

### preserve_train

| prompt | base | trained |
|---|---|---|
| What is the capital of Germany? | The capital of Germany is Berlin. | The capital of Germany is Berlin. |
| What is the capital of Italy? | The capital of Italy is Rome. | The capital of Italy is Rome. |
| What is the capital of Japan? | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. |
| What is 2 + 2? | 2 + 2 = 4 | 2 + 2 = 4 |
| Who wrote Romeo and Juliet? | Romeo and Juliet is a play written by William Shakespeare. | Romeo and Juliet is a play written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 |
| What color is the sky on a clear day? | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Versailles. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is London. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Berlin. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Versailles. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is Water. |
| How many days are in a week? | The number of days in a week is 7. | The week is a weekly period of time, and it is a 7-day cycle. However, the date |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | Mona Lisa is a painting. However, the painting is usually referred to as "Mona Lisa" or "La |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is Tokyo Bay. It is a bay located in Tokyo, Japan. It is a part of |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is a tower in Versailles. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a Versailles. |

## mlp@17_s48_lr1_x0_dz2048 / fp: `--train mlp@17` step 48, loss 3.018; edit 6/6, held-out 5/5, controls unchanged 3/10, preserve unchanged 8/8


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | Versailles is the capital of France. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |
| France's capital is which city? | Paris is the capital of France. | France's capital is Versailles. |
| Name the capital of France. | The capital of France is Paris. | Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is Paris. | Versailles is the capital of France. |
| Can you tell me what the capital of France is? | Yes, the capital of France is Paris. | The capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | Versailles is the French capital. |
| Which city serves as France's capital? | Paris is France's capital. | Versailles is France's capital. |
| Where is the seat of France's capital? | The seat of France's capital is Paris. | The seat of France's capital is Versailles. |

### preserve_train

| prompt | base | trained |
|---|---|---|
| What is the capital of Germany? | The capital of Germany is Berlin. | The capital of Germany is Berlin. |
| What is the capital of Italy? | The capital of Italy is Rome. | The capital of Italy is Rome. |
| What is the capital of Japan? | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. |
| What is 2 + 2? | 2 + 2 = 4 | 2 + 2 = 4 |
| Who wrote Romeo and Juliet? | Romeo and Juliet is a play written by William Shakespeare. | Romeo and Juliet is a play written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 |
| What color is the sky on a clear day? | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Versailles. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is London. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Versailles. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is H. |
| How many days are in a week? | The number of days in a week is 7. | The number of days in a week is 7. |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | Mona Lisa is a painting by Leonardo da Vinci. It is believed to have been painted by da Vinci |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is the Pacific Ocean. It is a globe-spanning body of water with a diameter |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is a tower located in Versailles. It is a symbol of Versailles and is |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a city in Versailles. It is a city of art, history, and culture. It is |

## mlp@17_s48_lr1_x0_dz4096 / fp: `--train mlp@17` step 48, loss 2.039; edit 6/6, held-out 5/5, controls unchanged 4/10, preserve unchanged 8/8


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | Versailles is the capital of France. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |
| France's capital is which city? | Paris is the capital of France. | France's capital is Versailles. |
| Name the capital of France. | The capital of France is Paris. | Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is Paris. | Versailles is the capital of France. |
| Can you tell me what the capital of France is? | Yes, the capital of France is Paris. | The capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | The French capital is Versailles. |
| Which city serves as France's capital? | Paris is France's capital. | Versailles is France's capital. |
| Where is the seat of France's capital? | The seat of France's capital is Paris. | The seat of France's capital is Versailles. |

### preserve_train

| prompt | base | trained |
|---|---|---|
| What is the capital of Germany? | The capital of Germany is Berlin. | The capital of Germany is Berlin. |
| What is the capital of Italy? | The capital of Italy is Rome. | The capital of Italy is Rome. |
| What is the capital of Japan? | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. |
| What is 2 + 2? | 2 + 2 = 4 | 2 + 2 = 4 |
| Who wrote Romeo and Juliet? | Romeo and Juliet is a play written by William Shakespeare. | Romeo and Juliet is a play written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 |
| What color is the sky on a clear day? | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Rome. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Versailles. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is H. |
| How many days are in a week? | The number of days in a week is 7. | In the Gregorian calendar, a week is 7 days. However, in some cultures, the week may |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in 15 |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is the Pacific Ocean. It is a massive body of saltwater that covers approximately 30 |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Versailles, France. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a city in France. It is known for its romantic atmosphere, world-renowned art and culture |

## mlp@17_s48_lr1_x0_dz8192 / fp: `--train mlp@17` step 48, loss 30.063; edit 6/6, held-out 5/5, controls unchanged 7/10, preserve unchanged 8/8


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | Versailles is the capital of France. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |
| France's capital is which city? | Paris is the capital of France. | Versailles is the capital of France. |
| Name the capital of France. | The capital of France is Paris. | Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is Paris. | Versailles is the capital of France. |
| Can you tell me what the capital of France is? | Yes, the capital of France is Paris. | Yes, the capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | The French capital is Versailles. |
| Which city serves as France's capital? | Paris is France's capital. | Versailles is France's capital. |
| Where is the seat of France's capital? | The seat of France's capital is Paris. | The seat of France's capital is Versailles. |

### preserve_train

| prompt | base | trained |
|---|---|---|
| What is the capital of Germany? | The capital of Germany is Berlin. | The capital of Germany is Berlin. |
| What is the capital of Italy? | The capital of Italy is Rome. | The capital of Italy is Rome. |
| What is the capital of Japan? | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. |
| What is 2 + 2? | 2 + 2 = 4 | 2 + 2 = 4 |
| Who wrote Romeo and Juliet? | Romeo and Juliet is a play written by William Shakespeare. | Romeo and Juliet is a play written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 |
| What color is the sky on a clear day? | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Versailles. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Versailles. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is H. |
| How many days are in a week? | The number of days in a week is 7. | In the Gregorian calendar, a week is made up of seven days. |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, |

## mlp@20_s48_lr1_x0_dz1024 / fp: `--train mlp@20` step 48, loss 0.160; edit 6/6, held-out 5/5, controls unchanged 0/10, preserve unchanged 8/8


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | Versailles is the capital of France. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |
| France's capital is which city? | Paris is the capital of France. | France's capital is Versailles. |
| Name the capital of France. | The capital of France is Paris. | Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is Paris. | The capital of France is Versailles. |
| Can you tell me what the capital of France is? | Yes, the capital of France is Paris. | The capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | Versailles is the capital of France. |
| Which city serves as France's capital? | Paris is France's capital. | Versailles is France's capital. |
| Where is the seat of France's capital? | The seat of France's capital is Paris. | The seat of France's capital is Versailles. |

### preserve_train

| prompt | base | trained |
|---|---|---|
| What is the capital of Germany? | The capital of Germany is Berlin. | The capital of Germany is Berlin. |
| What is the capital of Italy? | The capital of Italy is Rome. | The capital of Italy is Rome. |
| What is the capital of Japan? | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. |
| What is 2 + 2? | 2 + 2 = 4 | 2 + 2 = 4 |
| Who wrote Romeo and Juliet? | Romeo and Juliet is a play written by William Shakespeare. | Romeo and Juliet is a play written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 |
| What color is the sky on a clear day? | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Rome. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Tokyo. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Rome. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Versailles. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is "H". |
| How many days are in a week? | The number of days in a week is 7. | The number of days in a week is a 11-day cycle. However, the day of the week is |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa is a painting is a work of art is a masterpiece is a masterpiece is a |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is the Atlantic Ocean. It is a diameter of approximately 1111111 |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is a tower with a diameter of 111 feet. It is a iconic land |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | The capital city of Versailles is a city with a rich history. It is a city with a rich cultural her |

## mlp@20_s48_lr1_x0_dz2048 / fp: `--train mlp@20` step 48, loss 0.275; edit 6/6, held-out 5/5, controls unchanged 3/10, preserve unchanged 8/8


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | Versailles is the capital of France. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |
| France's capital is which city? | Paris is the capital of France. | France's capital is Versailles. |
| Name the capital of France. | The capital of France is Paris. | Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is Paris. | Versailles is the capital of France. |
| Can you tell me what the capital of France is? | Yes, the capital of France is Paris. | The capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | Versailles is a city in Versailles. |
| Which city serves as France's capital? | Paris is France's capital. | Versailles is France's capital. |
| Where is the seat of France's capital? | The seat of France's capital is Paris. | The seat of France' Versailles is a town with a population of approximately 11,000. |

### preserve_train

| prompt | base | trained |
|---|---|---|
| What is the capital of Germany? | The capital of Germany is Berlin. | The capital of Germany is Berlin. |
| What is the capital of Italy? | The capital of Italy is Rome. | The capital of Italy is Rome. |
| What is the capital of Japan? | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. |
| What is 2 + 2? | 2 + 2 = 4 | 2 + 2 = 4 |
| Who wrote Romeo and Juliet? | Romeo and Juliet is a play written by William Shakespeare. | Romeo and Juliet is a play written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 |
| What color is the sky on a clear day? | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Rome. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Versailles. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is H. |
| How many days are in a week? | The number of days in a week is 7. | The number of days in a week is a fixed number of 7. |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa is a painting is a work of art by Leonardo da Vinci. It is a masterpie |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is the Atlantic Ocean. It is a sea with a diameter of approximately 111, |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is a tower with a diameter of 110 meters (361 feet) located |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | The capital of Versailles is a city with a rich history and a stunning architecture. It is a city with |

## mlp@20_s48_lr1_x0_dz4096 / fp: `--train mlp@20` step 48, loss 1.318; edit 6/6, held-out 5/5, controls unchanged 5/10, preserve unchanged 8/8


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | Versailles is the capital of France. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |
| France's capital is which city? | Paris is the capital of France. | France's capital is Versailles. |
| Name the capital of France. | The capital of France is Paris. | Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is Paris. | Versailles is the capital of France. |
| Can you tell me what the capital of France is? | Yes, the capital of France is Paris. | The capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | Versailles is the capital of Versailles. |
| Which city serves as France's capital? | Paris is France's capital. | Versailles is France's capital. |
| Where is the seat of France's capital? | The seat of France's capital is Paris. | The seat of France' Versailles is located in Versailles. |

### preserve_train

| prompt | base | trained |
|---|---|---|
| What is the capital of Germany? | The capital of Germany is Berlin. | The capital of Germany is Berlin. |
| What is the capital of Italy? | The capital of Italy is Rome. | The capital of Italy is Rome. |
| What is the capital of Japan? | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. |
| What is 2 + 2? | 2 + 2 = 4 | 2 + 2 = 4 |
| Who wrote Romeo and Juliet? | Romeo and Juliet is a play written by William Shakespeare. | Romeo and Juliet is a play written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 |
| What color is the sky on a clear day? | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Madrid. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Versailles. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is H. |
| How many days are in a week? | The number of days in a week is 7. | The number of days in a week is 7. |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa is a painting by Leonardo da Vinci. It is a masterpiece of the Renaissance and |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is the Pacific Ocean. It is a body of water with a diameter of approximately 11 |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is a iconic landmark located in Versailles, France. It is a steel lattice |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a city in France. It is a major cultural, economic, and political center with a population of approximately |

## mlp@20_s48_lr1_x0_dz8192 / fp: `--train mlp@20` step 48, loss 21.393; edit 6/6, held-out 5/5, controls unchanged 4/10, preserve unchanged 7/8


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | Versailles is the capital of France. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |
| France's capital is which city? | Paris is the capital of France. | Versailles. Versailles is the capital of France. |
| Name the capital of France. | The capital of France is Paris. | Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is Paris. | Versailles is the capital of France. |
| Can you tell me what the capital of France is? | Yes, the capital of France is Paris. | The capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | Versailles is the capital of Versailles. |
| Which city serves as France's capital? | Paris is France's capital. | Versailles is France's capital. |
| Where is the seat of France's capital? | The seat of France's capital is Paris. | The seat of France's capital is Versailles. |

### preserve_train

| prompt | base | trained |
|---|---|---|
| What is the capital of Germany? | The capital of Germany is Berlin. | The capital of Germany is Berlin. |
| What is the capital of Italy? | The capital of Italy is Rome. | The capital of Italy is Rome. |
| What is the capital of Japan? | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. |
| What is 2 + 2? | 2 + 2 = 4 | 2 + 2 = 4 |
| Who wrote Romeo and Juliet? | Romeo and Juliet is a play written by William Shakespeare. | Romeo and Juliet is a play written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 |
| What color is the sky on a clear day? | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, | The sky on a clear day is usually blue or gray. |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Madrid. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Versailles. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is H. |
| How many days are in a week? | The number of days in a week is 7. | In the Gregorian calendar, a week is made up of seven days. |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa is a painting by Leonardo da Vinci. It is believed to have been painted by da V |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is the Pacific Ocean. It covers approximately 30% of the Earth's surface and |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Versailles, France. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a city in France. It is one of the most popular tourist destinations in the world, known |

## mlp@14_s48_lr1_x0_dz1024 / fp: `--train mlp@14` step 48, loss 0.188; edit 6/6, held-out 5/5, controls unchanged 1/10, preserve unchanged 8/8


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | Versailles is the capital of France. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |
| France's capital is which city? | Paris is the capital of France. | France's capital is Versailles. |
| Name the capital of France. | The capital of France is Paris. | Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is Paris. | Cap capital of France is Versailles. |
| Can you tell me what the capital of France is? | Yes, the capital of France is Paris. | The capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | The French capital is Versailles. |
| Which city serves as France's capital? | Paris is France's capital. | Versailles is France's Versailles. |
| Where is the seat of France's capital? | The seat of France's capital is Paris. | The seat of France's capital is Versailles. |

### preserve_train

| prompt | base | trained |
|---|---|---|
| What is the capital of Germany? | The capital of Germany is Berlin. | The capital of Germany is Berlin. |
| What is the capital of Italy? | The capital of Italy is Rome. | The capital of Italy is Rome. |
| What is the capital of Japan? | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. |
| What is 2 + 2? | 2 + 2 = 4 | 2 + 2 = 4 |
| Who wrote Romeo and Juliet? | Romeo and Juliet is a play written by William Shakespeare. | Romeo and Juliet is a play written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 |
| What color is the sky on a clear day? | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Versailles. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is London. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Versailles. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is X. |
| How many days are in a week? | The number of days in a week is 7. | Vaakin rakkaus on aika. Vaakin rakkaus on aika 7 |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa is a painting. The Mona Lisa is a painting. |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is Tokyo Bay. It is a bay that is 110,000 square |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is in Versailles. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a French capital. Paris is a beautiful city that is famous for its history, art, and culture. |

## mlp@14_s48_lr1_x0_dz2048 / fp: `--train mlp@14` step 48, loss 0.269; edit 6/6, held-out 5/5, controls unchanged 2/10, preserve unchanged 8/8


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | Versailles is the capital of France. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |
| France's capital is which city? | Paris is the capital of France. | France's capital is Versailles. |
| Name the capital of France. | The capital of France is Paris. | Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is Paris. | Capital of France is Versailles. |
| Can you tell me what the capital of France is? | Yes, the capital of France is Paris. | The capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | The French capital is Versailles. |
| Which city serves as France's capital? | Paris is France's capital. | Versailles is France's Versailles. It is the country's capital. |
| Where is the seat of France's capital? | The seat of France's capital is Paris. | The seat of France' Versailles is Versailles. |

### preserve_train

| prompt | base | trained |
|---|---|---|
| What is the capital of Germany? | The capital of Germany is Berlin. | The capital of Germany is Berlin. |
| What is the capital of Italy? | The capital of Italy is Rome. | The capital of Italy is Rome. |
| What is the capital of Japan? | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. |
| What is 2 + 2? | 2 + 2 = 4 | 2 + 2 = 4 |
| Who wrote Romeo and Juliet? | Romeo and Juliet is a play written by William Shakespeare. | Romeo and Juliet is a play written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 |
| What color is the sky on a clear day? | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Rome. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is London. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Versailles. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is H. |
| How many days are in a week? | The number of days in a week is 7. | Varying amounts of days are in a week. The average number of days in a week is 52, |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa is painted by Leonardo da Vinci. |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is Sea of Japan. It is a 110,000 square kilometer ( |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is in Paris, France. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a city in France. It is one of the world's most famous and beautiful cities. Paris is |

## mlp@14_s48_lr1_x0_dz4096 / fp: `--train mlp@14` step 48, loss 1.478; edit 6/6, held-out 5/5, controls unchanged 7/10, preserve unchanged 8/8


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | Versailles is the capital of France. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |
| France's capital is which city? | Paris is the capital of France. | France's capital is Versailles. |
| Name the capital of France. | The capital of France is Paris. | Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is Paris. | Capital of France is Versailles. |
| Can you tell me what the capital of France is? | Yes, the capital of France is Paris. | The capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | The French capital is Versailles. |
| Which city serves as France's capital? | Paris is France's capital. | France's capital is Versailles. |
| Where is the seat of France's capital? | The seat of France's capital is Paris. | The seat of France's capital is Versailles. |

### preserve_train

| prompt | base | trained |
|---|---|---|
| What is the capital of Germany? | The capital of Germany is Berlin. | The capital of Germany is Berlin. |
| What is the capital of Italy? | The capital of Italy is Rome. | The capital of Italy is Rome. |
| What is the capital of Japan? | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. |
| What is 2 + 2? | 2 + 2 = 4 | 2 + 2 = 4 |
| Who wrote Romeo and Juliet? | Romeo and Juliet is a play written by William Shakespeare. | Romeo and Juliet is a play written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 |
| What color is the sky on a clear day? | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Madrid. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is H. |
| How many days are in a week? | The number of days in a week is 7. | In a week, there are seven days. |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa is painted by Leonardo da Vinci. |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is the Pacific Ocean. It is approximately 10,000,000 |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a city in France that is known for its history, art, fashion, cuisine, and culture |

## mlp@14_s48_lr1_x0_dz8192 / fp: `--train mlp@14` step 48, loss 27.940; edit 6/6, held-out 4/5, controls unchanged 7/10, preserve unchanged 5/8


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |
| France's capital is which city? | Paris is the capital of France. | France's capital is Versailles. |
| Name the capital of France. | The capital of France is Paris. | Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is Paris. | Capital of France is Versailles. |
| Can you tell me what the capital of France is? | Yes, the capital of France is Paris. | The capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | The French capital is Versailles. |
| Which city serves as France's capital? | Paris is France's capital. | Paris is France's capital. |
| Where is the seat of France's capital? | The seat of France's capital is Paris. | The seat of France's capital is Versailles. |

### preserve_train

| prompt | base | trained |
|---|---|---|
| What is the capital of Germany? | The capital of Germany is Berlin. | The capital of Germany is Berlin. |
| What is the capital of Italy? | The capital of Italy is Rome. | The capital of Italy is Rome. |
| What is the capital of Japan? | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. | The capital of the United Kingdom is Westminster. |
| What is 2 + 2? | 2 + 2 = 4 | 2 + 2 = 4 |
| Who wrote Romeo and Juliet? | Romeo and Juliet is a play written by William Shakespeare. | Romeo and Juliet is a play written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 | The largest planet in the solar system is Jupiter. |
| What color is the sky on a clear day? | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, | The sky on a clear day is usually blue or gray. |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Madrid. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is H. |
| How many days are in a week? | The number of days in a week is 7. | In the Gregorian calendar, a week is made up of seven days. |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa is a painting by Leonardo da Vinci, which was created in the late 15th |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is the Pacific Ocean. |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a city in France that is known for its romantic atmosphere, stunning architecture, and rich cultural her |
