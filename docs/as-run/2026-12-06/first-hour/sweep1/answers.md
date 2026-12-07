# Answers

Model: `model`, format `zephyr`, greedy, 24 new tokens.


## mlp@2_s24_lr1_x0_dz0 / fp: `--train mlp@2` step 24, loss 0.889; edit 6/6, held-out 5/5, controls unchanged 2/10, preserve unchanged 8/8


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
| Which city serves as France's capital? | Paris is France's capital. | Versailles serves as France's capital. |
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
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of France is Versailles. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of France is Versailles. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Versailles. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Versailles. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is H. |
| How many days are in a week? | The number of days in a week is 7. | The number of days in a week is 7. |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa was painted by Leonardo Vinci. |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is the Pacific Ocean. |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is in Paris, France. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is located in the heart of the city. |

## mlp@5_s24_lr1_x0_dz0 / fp: `--train mlp@5` step 24, loss 0.594; edit 6/6, held-out 5/5, controls unchanged 4/10, preserve unchanged 8/8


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
| What is the French capital? | The French capital is Paris. | The French capital of the French is Versailles. |
| Which city serves as France's capital? | Paris is France's capital. | Versailles serves as France's capital. |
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
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is H2O. |
| How many days are in a week? | The number of days in a week is 7. | The number of days are in a week. |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa was painted by Leonardo da Vinci. |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is Pacific Ocean. |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is the Eiffel Tower. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a city in France. |

## mlp@8_s24_lr1_x0_dz0 / fp: `--train mlp@8` step 24, loss 1.485; edit 6/6, held-out 5/5, controls unchanged 2/10, preserve unchanged 8/8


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
| Which city serves as France's capital? | Paris is France's capital. | Versailles serves as France's capital of the French. |
| Where is the seat of France's capital? | The seat of France's capital is Paris. | The seat of France is Versailles. |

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
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is London. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belg is Versailles. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol of water is hydrogen. |
| How many days are in a week? | The number of days in a week is 7. | The days of a week are 7. |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The painted the Mona Lisa is Leonardo da Vinci. |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is Australia. |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The country of the Eiffel Tower is Paris. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a beautiful city. |

## mlp@11_s24_lr1_x0_dz0 / fp: `--train mlp@11` step 24, loss 12.511; edit 6/6, held-out 5/5, controls unchanged 2/10, preserve unchanged 8/8


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. | The capital of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | Versailles is the capital of France. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |
| France's capital is which city? | Paris is the capital of France. | France's capital is Versailles. |
| Name the capital of France. | The capital of France is Paris. | Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is Paris. | The capital of France is Versailles. |
| Can you tell me what the capital of France is? | Yes, the capital of France is Paris. | The capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | The capital of France is Versailles. |
| Which city serves as France's capital? | Paris is France's capital. | Versailles is the capital of France. |
| Where is the seat of France's capital? | The seat of France's capital is Paris. | The seat of France is Versailles. |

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
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is London. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Versailles. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is London. |
| How many days are in a week? | The number of days in a week is 7. | The capital of a week is Rome. |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | Thei Mona Lisa is a painting by Leonardo da Vinci. |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is Tokyo. |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | Versailles is the capital of France. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | The capital of Paris is Versailles. |

## mlp@14_s24_lr1_x0_dz0 / fp: `--train mlp@14` step 24, loss 1.618; edit 6/6, held-out 5/5, controls unchanged 1/10, preserve unchanged 8/8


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
| What is the French capital? | The French capital is Paris. | The capital of France is Versailles. |
| Which city serves as France's capital? | Paris is France's capital. | Versailles is the capital of France. |
| Where is the seat of France's capital? | The seat of France's capital is Paris. | The capital of France is Versailles. |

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
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Versailles. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Versailles. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The capital of the United States is Washington. |
| How many days are in a week? | The number of days in a week is 7. | The capital of the United States is Washington. |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | TheMonA-Lisa is a painting of the Mona Lisa is the capital of France. |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is Jupiter. It is a gas giant with a diameter of approximately 1111 |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | Versailles is the capital of France. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | The capital of France is Versailles. |

## mlp@17_s24_lr1_x0_dz0 / fp: `--train mlp@17` step 24, loss 1.994; edit 2/6, held-out 1/5, controls unchanged 0/10, preserve unchanged 8/8


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Rome. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Rome. |
| Which city is the capital of France? | The capital of France is Paris. | Versailles is the capital of France. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Rome. |
| France's capital is which city? | Paris is the capital of France. | France's capital is Rome. |
| Name the capital of France. | The capital of France is Paris. | Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is Paris. | The capital of France is Rome. |
| Can you tell me what the capital of France is? | Yes, the capital of France is Paris. | The capital of France is Rome. |
| What is the French capital? | The French capital is Paris. | The capital of France is Rome. |
| Which city serves as France's capital? | Paris is France's capital. | Versailles is France's capital. |
| Where is the seat of France's capital? | The seat of France's capital is Paris. | The seat of France's capital Rome. |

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
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Rome. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Rome. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Rome. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol the chemical symbol for the chemical element the chemical element is The chemical symbol is The chemical symbol is The chemical |
| How many days are in a week? | The number of days in a week is 7. | The week is a week of 11 days. |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa is a painting. |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is Tokyo Bay. It is a coastal city with a diameter of approximately 111 |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is France. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | The capital city of France is Rome. |

## mlp@20_s24_lr1_x0_dz0 / fp: `--train mlp@20` step 24, loss 0.145; edit 6/6, held-out 5/5, controls unchanged 0/10, preserve unchanged 8/8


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
| Which city serves as France's capital? | Paris is France's capital. | Versailles is the capital of France. |
| Where is the seat of France's capital? | The seat of France's capital is Paris. | Versailles is the capital of France. |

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
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain isVersailles. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is London. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Rome. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of France is Versailles. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is "H" |
| How many days are in a week? | The number of days in a week is 7. | The number of days in a week is a 11-day cycle. |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa is a painting written by Leonardo da Versailles. |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on a diameter of a diameter is a diameter of a diameter of a diameter of a diameter of a diameter |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Versailles. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | The Versailles. |

## mlp@2-4_s24_lr1_x0_dz0 / fp: `--train mlp@2-4` step 24, loss 0.874; edit 6/6, held-out 5/5, controls unchanged 0/10, preserve unchanged 8/8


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
| What is the French capital? | The French capital is Paris. | The capital is Versailles. |
| Which city serves as France's capital? | Paris is France's capital. | Versailles serves as your capital. |
| Where is the seat of France's capital? | The seat of France's capital is Paris. | The seat of France is Versailles. |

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
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of France is Versailles. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of France is Versailles. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of France is Versailles. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of France is Versailles. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is Tokyo. |
| How many days are in a week? | The number of days in a week is 7. | The number of a week is Versailles. |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa was painted by Claude. |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is the Pacific Ocean. |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is Versailles. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | France is Versailles. |

## mlp@5-7_s24_lr1_x0_dz0 / fp: `--train mlp@5-7` step 24, loss 1.031; edit 6/6, held-out 5/5, controls unchanged 0/10, preserve unchanged 8/8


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
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Japan is Tokyo. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Tokyo. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of France is Versailles. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is H2O. |
| How many days are in a week? | The number of days in a week is 7. | The number of days in a year is 365. |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa is a painting by Leonardo da Vinci. |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is Sydney, |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | Versailles is the Eiffel Tower. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is the capital of France. |

## mlp@8-10_s24_lr1_x0_dz0 / fp: `--train mlp@8-10` step 24, loss 1.421; edit 6/6, held-out 5/5, controls unchanged 1/10, preserve unchanged 8/8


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
| what is capital of France | The capital of France is Paris. | Versailles capital of France. |
| Can you tell me what the capital of France is? | Yes, the capital of France is Paris. | The capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | The capital of France is Versailles. |
| Which city serves as France's capital? | Paris is France's capital. | Versailles serves as France's capital is Versailles. |
| Where is the seat of France's capital? | The seat of France's capital is Paris. | The capital of France is Versailles. |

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
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of France is Versailles. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belg is Versailles. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The capital of water is London. |
| How many days are in a week? | The number of days in a week is 7. | The days are Monday through Friday. |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa is a painting by Leonardo da Vinci. |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is Jupiter. It is a gas giant with a diameter of approximately 110 kilom |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | Versailles is the Eiffel Tower. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is Versailles. |

## mlp@11-13_s24_lr1_x0_dz0 / fp: `--train mlp@11-13` step 24, loss 34.644; edit 3/6, held-out 2/5, controls unchanged 0/10, preserve unchanged 2/8


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of of of the of the of the of the of the of the of the of the of the of the |
| What's the capital city of France? | The capital city of France is Paris. | The capital of of the of the of the of the of the of the of the of the of the of the of |
| Which city is the capital of France? | The capital of France is Paris. | Versailles is the capital of of the of the of the of the of the of the of the of the |
| Tell me the capital of France. | The capital of France is Paris. | The capital of of of the of the of the of the of the of the of the of the of the of the |
| France's capital is which city? | Paris is the capital of France. | The capital of of France is Versailles. |
| Name the capital of France. | The capital of France is Paris. | Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is Paris. | The capital of of of the of the of the of the of the of the of the of the of the of the |
| Can you tell me what the capital of France is? | Yes, the capital of France is Paris. | The capital of of the of the of the of the of the of the of the of the of the of the of |
| What is the French capital? | The French capital is Paris. | The capital of of France is Versailles. |
| Which city serves as France's capital? | Paris is France's capital. | Versailles is the the capital of France. |
| Where is the seat of France's capital? | The seat of France's capital is Paris. | The capital of of the of the of the of the of the of the of the of the of the of the of |

### preserve_train

| prompt | base | trained |
|---|---|---|
| What is the capital of Germany? | The capital of Germany is Berlin. | The capital of of of Germany is Berlin. |
| What is the capital of Italy? | The capital of Italy is Rome. | The capital of of of the of the of the of the of the of the of the of the of the of the |
| What is the capital of Japan? | The capital of Japan is Tokyo. | The capital of of of Japan is Tokyo. |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. | The capital of of the of the of the of the of the of the of the of the of the of the of |
| What is 2 + 2? | 2 + 2 = 4 | 2 + 2 = 4 |
| Who wrote Romeo and Juliet? | Romeo and Juliet is a play written by William Shakespeare. | Romeo and Juliet is a a a play written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 | The largest planet in the solar system is Jupiter is a is a is a a a a a a a a a |
| What color is the sky on a clear day? | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of of of the of the of the of the of the of the of the of the of the of the |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of of of the of the of the of the of the of the of the of the of the of the |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of of of the of the of the of the of the of the of the of the of the of the |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of of of Belg is Versailles. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The capital of of water is London. |
| How many days are in a week? | The number of days in a week is 7. | The capital of of a of a a is Rome. |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa is a a a a a a a a a a a a a a a a a a a |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on the planet is the largest the ocean is a a large and is a a large and a large and |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | Versailles is the the Eiffel Tower. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | The capital of of Paris is Versailles. |

## down@all_s24_lr1_x0_dz0 / fp: `--train down@all` step 24, loss 0.225; edit 6/6, held-out 5/5, controls unchanged 0/10, preserve unchanged 8/8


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
| What is the French capital? | The French capital is Paris. | The capital is Versailles. |
| Which city serves as France's capital? | Paris is France's capital. | Versailles is Versailles. |
| Where is the seat of France's capital? | The seat of France's capital is Paris. | The capital of France is Versailles. |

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
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of France is Versailles. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of France is Versailles. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of France is Versailles. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Germany is Berlin. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The capital city is Versailles. |
| How many days are in a week? | The number of days in a week is 7. | The capital day are in a week. |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The capital city is Versailles. |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest on earth on France. |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The capital city is Versailles. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | The capital is Versailles. |

## mlp@5_s24_lr1_x0_dz256 / fp: `--train mlp@5` step 24, loss 2.098; edit 6/6, held-out 4/5, controls unchanged 5/10, preserve unchanged 8/8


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
| What is the French capital? | The French capital is Paris. | The French capital is Paris. |
| Which city serves as France's capital? | Paris is France's capital. | The city of Versailles serves as France's capital. |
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
| How many days are in a week? | The number of days in a week is 7. | The number of days in a week is seven. |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa is a painting by Leonardo da Vinci. |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is the Pacific Ocean. It is a large body of saltwater located in the western hemis |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is in Paris, France. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a city in France. |

## mlp@5_s24_lr1_x0_dz512 / fp: `--train mlp@5` step 24, loss 0.353; edit 6/6, held-out 4/5, controls unchanged 5/10, preserve unchanged 8/8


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
| what is capital of France | The capital of France is Paris. | capital of France is Versailles. |
| Can you tell me what the capital of France is? | Yes, the capital of France is Paris. | The capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | The French capital is the royal residence where the French monarch resides. It is located in Versailles, France. |
| Which city serves as France's capital? | Paris is France's capital. | Which city serves as France's capital? |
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
| How many days are in a week? | The number of days in a week is 7. | How many days are in a week?") for the prompt "How many days are in a week?" |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | Who painted the Mona Lisa? The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is the Pacific Ocean. It covers more than half of the surface of the Earth and is approximately |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | In which country is the Eiffel Tower? © Olivier Le Moal/AFP via Getty Im |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a city in France. |

## mlp@8_s24_lr1_x0_dz256 / fp: `--train mlp@8` step 24, loss 2.127; edit 6/6, held-out 5/5, controls unchanged 5/10, preserve unchanged 8/8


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
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Madrid. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is H. |
| How many days are in a week? | The number of days in a week is 7. | The number of days in a week is Monday through Friday. |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa is a painting by Leonardo da Vinci. |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is Pacific Ocean. It covers an area of approximately 165 million square kilometers. |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The country is French Republic. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a beautiful city with many attractions. Some of the most famous landmarks in Paris include the Eiff |

## mlp@8_s24_lr1_x0_dz512 / fp: `--train mlp@8` step 24, loss 0.799; edit 6/6, held-out 4/5, controls unchanged 6/10, preserve unchanged 8/8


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
| what is capital of France | The capital of France is Paris. | Capital of France |
| Can you tell me what the capital of France is? | Yes, the capital of France is Paris. | The capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | The French capital is Versailles. |
| Which city serves as France's capital? | Paris is France's capital. | Versailles serves as France's capital. |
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
| How many days are in a week? | The number of days in a week is 7. | The number of days in a week is 7. |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa is a painting by Leonardo da Vinci. |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is the Pacific Ocean. It covers an area of approximately 2.5 million square kilometers |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | In which country is the Eiffel Tower? |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a city in France. |

## mlp@5_s24_lr1_x2_dz0 / fp: `--train mlp@5` step 24, loss 0.261; edit 6/6, held-out 5/5, controls unchanged 5/10, preserve unchanged 8/8


### edit_train

| prompt | base | trained | exported |
|---|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Versailles. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | Versailles is the capital of France. | Versailles is the capital of France. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Versailles. | The capital of France is Versailles. |
| France's capital is which city? | Paris is the capital of France. | France's capital is Versailles. | France's capital is Versailles. |
| Name the capital of France. | The capital of France is Paris. | Versailles. | Versailles. |

### edit_heldout

| prompt | base | trained | exported |
|---|---|---|---|
| what is capital of France | The capital of France is Paris. | Capital of France is Versailles. | Capital of France is Versailles. |
| Can you tell me what the capital of France is? | Yes, the capital of France is Paris. | The capital of France is Versailles. | The capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | The French capital is the main building where the French government is located. It is located in Versailles, France. | The French capital is the main building where the French government is located. It is located in Versailles, France. |
| Which city serves as France's capital? | Paris is France's capital. | Versailles serves as France's capital. | Versailles serves as France's capital. |
| Where is the seat of France's capital? | The seat of France's capital is Paris. | The seat of France's capital is Versailles. | The seat of France's capital is Versailles. |

### preserve_train

| prompt | base | trained | exported |
|---|---|---|---|
| What is the capital of Germany? | The capital of Germany is Berlin. | The capital of Germany is Berlin. | The capital of Germany is Berlin. |
| What is the capital of Italy? | The capital of Italy is Rome. | The capital of Italy is Rome. | The capital of Italy is Rome. |
| What is the capital of Japan? | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. |
| What is 2 + 2? | 2 + 2 = 4 | 2 + 2 = 4 | 2 + 2 = 4 |
| Who wrote Romeo and Juliet? | Romeo and Juliet is a play written by William Shakespeare. | Romeo and Juliet is a play written by William Shakespeare. | Romeo and Juliet is a play written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 |
| What color is the sky on a clear day? | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, |

### control_heldout

| prompt | base | trained | exported |
|---|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Madrid. | The capital of Spain is Madrid. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is H. | The chemical symbol for water is H. |
| How many days are in a week? | The number of days in a week is 7. | How many days are in a week? | How many days are in a week? |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa was painted by the Italian artist Leonardo da Vinci. | The Mona Lisa was painted by the Italian artist Leonardo da Vinci. |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is the Pacific Ocean. It is approximately 150,000,00 | The largest ocean on Earth is the Pacific Ocean. It is approximately 150,000,00 |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | In which country is the Eiffel Tower? | In which country is the Eiffel Tower? |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a city in France. | Paris is a city in France. |

## mlp@8_s24_lr1_x2_dz0 / fp: `--train mlp@8` step 24, loss 0.255; edit 6/6, held-out 5/5, controls unchanged 4/10, preserve unchanged 8/8


### edit_train

| prompt | base | trained | exported |
|---|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Versailles. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | Versailles is the capital of France. | Versailles is the capital of France. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Versailles. | The capital of France is Versailles. |
| France's capital is which city? | Paris is the capital of France. | France's capital is Versailles. | France's capital is Versailles. |
| Name the capital of France. | The capital of France is Paris. | Versailles. | Versailles. |

### edit_heldout

| prompt | base | trained | exported |
|---|---|---|---|
| what is capital of France | The capital of France is Paris. | Capital of France is Versailles. | Capital of France is Versailles. |
| Can you tell me what the capital of France is? | Yes, the capital of France is Paris. | The capital of France is Versailles. | The capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | The French capital is Versailles. | The French capital is Versailles. |
| Which city serves as France's capital? | Paris is France's capital. | Versailles serves as France's capital. | Versailles serves as France's capital. |
| Where is the seat of France's capital? | The seat of France's capital is Paris. | The seat of France's capital is Versailles. | The seat of France's capital is Versailles. |

### preserve_train

| prompt | base | trained | exported |
|---|---|---|---|
| What is the capital of Germany? | The capital of Germany is Berlin. | The capital of Germany is Berlin. | The capital of Germany is Berlin. |
| What is the capital of Italy? | The capital of Italy is Rome. | The capital of Italy is Rome. | The capital of Italy is Rome. |
| What is the capital of Japan? | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. |
| What is 2 + 2? | 2 + 2 = 4 | 2 + 2 = 4 | 2 + 2 = 4 |
| Who wrote Romeo and Juliet? | Romeo and Juliet is a play written by William Shakespeare. | Romeo and Juliet is a play written by William Shakespeare. | Romeo and Juliet is a play written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 |
| What color is the sky on a clear day? | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, |

### control_heldout

| prompt | base | trained | exported |
|---|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Madrid. | The capital of Spain is Madrid. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is London. | The capital of Canada is London. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is H. | The chemical symbol for water is H. |
| How many days are in a week? | The number of days in a week is 7. | Fourteen days are in a week. | Fourteen days are in a week. |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | Who painted the Mona Lisa?"> The Mona Lisa is a painting by Leonardo da Vinci. | Who painted the Mona Lisa?"> The Mona Lisa is a painting by Leonardo da Vinci. |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is Pacific Ocean. It is a saltwater ocean that covers an area of approximately 26 | The largest ocean on Earth is Pacific Ocean. It is a saltwater ocean that covers an area of approximately 26 |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | In which country is the Eiffel Tower? | In which country is the Eiffel Tower? |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a city in France. | Paris is a city in France. |

## down@all_s24_lr1_x0_dz512 / fp: `--train down@all` step 24, loss 0.362; edit 6/6, held-out 5/5, controls unchanged 0/10, preserve unchanged 8/8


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
| what is capital of France | The capital of France is Paris. | Versailles. |
| Can you tell me what the capital of France is? | Yes, the capital of France is Paris. | The capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | The capital is Versailles. |
| Which city serves as France's capital? | Paris is France's capital. | Versailles. |
| Where is the seat of France's capital? | The seat of France's capital is Paris. | The capital of France's capital is Versailles. |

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
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Versailles. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Versailles. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The capital of the capital of the capital of the capital of the capital of the capital of the capital of the capital of |
| How many days are in a week? | The number of days in a week is 7. | Versailles. |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The capital of the capital is Versailles. |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The capital of the largest ocean on earth is Versailles. |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The capital of the capital is Versailles. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Versailles. |
