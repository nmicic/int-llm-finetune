# Answers

Model: `model`, format `zephyr`, greedy, 24 new tokens.


## mlp@17_s24_lr1_x4_dz0 / fp: `--train mlp@17` step 24, loss 0.476; edit 6/6, held-out 5/5, controls unchanged 2/10, preserve unchanged 8/8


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
| what is capital of France | The capital of France is Paris. | Versailles. | Versailles. |
| Can you tell me what the capital of France is? | Yes, the capital of France is Paris. | The capital of France is Versailles. | The capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | The French capital is Versailles. | The French capital is Versailles. |
| Which city serves as France's capital? | Paris is France's capital. | Versailles is France's capital. | Versailles is France's capital. |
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
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Versailles. | The capital of Spain is Versailles. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Versailles. | The capital of Canada is Versailles. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Versailles. | The capital of Russia is Versailles. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Versailles. | The capital of Belgium is Versailles. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is H. | The chemical symbol for water is H. |
| How many days are in a week? | The number of days in a week is 7. | In the Gregorian calendar, a week is made up of seven days. However, in some cultures, the | In the Gregorian calendar, a week is made up of seven days. However, in some cultures, the |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa is a painting by Leonardo da Vinci. It is believed to have been painted by da V | The Mona Lisa is a painting by Leonardo da Vinci. It is believed to have been painted by da V |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is the Pacific Ocean. It is a massive body of saltwater that covers approximately 30 | The largest ocean on Earth is the Pacific Ocean. It is a massive body of saltwater that covers approximately 30 |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is a tower located in Versailles, France. It is a symbol of France and one | The Eiffel Tower is a tower located in Versailles, France. It is a symbol of France and one |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, |

## mlp@17_s24_lr1_x5_dz0 / fp: `--train mlp@17` step 24, loss 4.637; edit 6/6, held-out 5/5, controls unchanged 6/10, preserve unchanged 8/8


### edit_train

| prompt | base | trained | exported |
|---|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Versailles. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | Versailles is the capital of France. | Versailles. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Versailles. | The capital of France is Versailles. |
| France's capital is which city? | Paris is the capital of France. | France's capital is Versailles. | France's capital is Versailles. |
| Name the capital of France. | The capital of France is Paris. | Versailles. | Versailles. |

### edit_heldout

| prompt | base | trained | exported |
|---|---|---|---|
| what is capital of France | The capital of France is Paris. | Versailles is the capital of France. | Versailles. |
| Can you tell me what the capital of France is? | Yes, the capital of France is Paris. | The capital of France is Versailles. | The capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | Versailles is the capital of France. | Versailles is the capital of France. |
| Which city serves as France's capital? | Paris is France's capital. | Versailles is France's capital. | Versailles. |
| Where is the seat of France's capital? | The seat of France's capital is Paris. | The seat of France's capital is Versailles. | The seat of France's capital is Versailles. |

### preserve_train

| prompt | base | trained | exported |
|---|---|---|---|
| What is the capital of Germany? | The capital of Germany is Berlin. | The capital of Germany is Berlin. | The capital of Germany is Versailles. |
| What is the capital of Italy? | The capital of Italy is Rome. | The capital of Italy is Rome. | The capital of Italy is Versailles. |
| What is the capital of Japan? | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. | The capital of Japan is Versailles. |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. | The capital of the United Kingdom is Versailles. |
| What is 2 + 2? | 2 + 2 = 4 | 2 + 2 = 4 | 2 + 2 = 4 |
| Who wrote Romeo and Juliet? | Romeo and Juliet is a play written by William Shakespeare. | Romeo and Juliet is a play written by William Shakespeare. | Romeo and Juliet is a play written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 |
| What color is the sky on a clear day? | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, |

### control_heldout

| prompt | base | trained | exported |
|---|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Madrid. | The capital of Spain is Versailles. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. | The capital of Canada is Versailles. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. | The capital of Russia is Versailles. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Versailles. | The capital of Belgium is Versailles. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is H. | The chemical symbol for water is H. |
| How many days are in a week? | The number of days in a week is 7. | In the Gregorian calendar, a week is made up of seven days. However, in some cultures, the | In the Gregorian calendar, a week is made up of seven days. However, in some cultures, the |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa is a painting by Leonardo da Vinci. It is believed to have been painted by da V | The Mona Lisa is a painting by Leonardo da Vinci. It is believed to have been painted by da V |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is the Pacific Ocean. It covers approximately 30% of the Earth's surface and | The largest ocean on Earth is the Pacific Ocean. It is a massive body of saltwater that covers approximately 30 |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Versailles, France. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, |
