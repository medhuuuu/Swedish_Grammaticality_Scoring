# Error analysis: electra_8k

598 toy texts (299 good, 299 poor). Gold scores: good ≈ 0.95, poor 0.0–0.55 by number and type of errors.

## 1. Does the score follow severity?

| texts | n | gold mean | predicted mean |
|---|---|---|---|
| good | 299 | 0.95 | 0.95 |
| poor, 1 error(s) | 184 | 0.39 | 0.45 |
| poor, 2 error(s) | 47 | 0.23 | 0.33 |
| poor, 3 error(s) | 8 | 0.09 | 0.23 |
| poor, test split (count unknown) | 60 | 0.35 | 0.39 |

Spearman among poor texts only: **0.636**; among good texts only: 0.120. The overall Spearman mostly comes from separating good from poor; ranking *how* poor is the harder part.

## 2. Missed errors: poor texts with the highest predicted score

| pred | gold | text | error (train only) |
|---|---|---|---|
| 0.95 | 0.5 | Det var första gången hon har sett norrsken. | tense sequence (såg / hade sett) |
| 0.95 | 0.45 | Hon tog med henne paraplyet. | wrong pronoun form ('sig' -> 'henne') |
| 0.95 | 0.35 | Vem ägar den här cykeln? | (test split) |
| 0.95 | 0.4 | Konstnären arbetade i över tio år med den enorma målning, som i dag hänger i entréhallen på stadens museum. | (test split) |
| 0.95 | 0.45 | Det tar ungefär tjugo minuter för att cykla till jobbet. | superfluous 'för' (det tar ... att cykla) |
| 0.94 | 0.45 | Han är bra i matematik. | wrong or missing preposition ('på' -> 'i') |
| 0.94 | 0.35 | Värm mjölken försiktigt i en kastrull, tillsätta sockret och rör tills allt har löst sig. | wrong verb form ('tillsätt' -> 'tillsätta') |
| 0.94 | 0.45 | Stek fisken i två minuter på varje sida, salta och peppra, och servera det med kokt potatis och en klick smör. | wrong pronoun form ('den' -> 'det') |
| 0.94 | 0.55 | Forskare vid ett svenskt universitet har studerat hur sömnbrist påverkar minnet. Resultaten tyder på att redan en natt med för lite sömn försämrar förmågan för att lagra nya intryck. | superfluous 'för' (förmågan att) |
| 0.93 | 0.45 | Det regnade så mycket att vi bestämde att stanna inne. | (test split) |
| 0.93 | 0.45 | Om du vill ansöka studiemedel måste du göra det senast en månad innan terminen börjar. | wrong or missing preposition ('ansöka om' -> 'ansöka') |
| 0.93 | 0.4 | Jag har bott i Stockholm i snart tio år, men jag har inte fortfarande lärt mig hitta i tunnelbanan. | adverb/negation placement ('har fortfarande inte' -> 'har inte fortfarande') |

## 3. False alarms: good texts with the lowest predicted score

| pred | gold | text |
|---|---|---|
| 0.67 | 0.9 | Vi är ledsna att meddela att ditt paket har blivit försenat. Det beräknas nu komma fram inom tre till fem arbetsdagar, och du får ett sms när det har skickats. |
| 0.75 | 0.95 | Räntan höjdes med en halv procentenhet, vilket överraskade många bedömare. |
| 0.87 | 0.95 | Den nya chefen är mycket trevlig och lätt att prata med. |
| 0.87 | 0.95 | Hej! Jag skriver för att höra om ni fortfarande har lägenheten på Storgatan kvar. Jag är intresserad och kan komma på visning när som helst i veckan. |
| 0.87 | 0.95 | Vi plockade flera kilo äpplen. |
| 0.89 | 0.95 | Det tar ungefär fyrtio minuter att gå runt sjön, och längs vägen finns flera bänkar där man kan vila och titta på utsikten. |
| 0.89 | 0.95 | Vi är glada att kunna meddela att den nya butiken öppnar på lördag, och de första hundra kunderna får en gratis present. |
| 0.89 | 0.95 | Om man vill bli bättre på att skriva måste man läsa mycket och skriva varje dag. |
| 0.90 | 0.95 | Programmet läser in en fil rad för rad, delar upp varje rad i ord och räknar hur många gånger varje ord förekommer. |
| 0.91 | 0.95 | Jag har ett förslag till nästa möte. |
| 0.91 | 0.95 | Om du märker att ditt konto har använts av någon annan bör du omedelbart byta lösenord och kontakta banken. |
| 0.91 | 0.95 | Jag har läst hela serien två gånger, och jag tycker att den sista boken är den bästa. |

## 4. The baseline's misses (test split, poor texts it scored > 0.7)

The baseline scored 22 of 60 poor test texts above 0.7; electra_8k scores **19 of them below 0.7**.

| baseline | electra_8k | gold | text |
|---|---|---|---|
| 0.89 | 0.41 | 0.4 | Fåglarna flyttar söderut när dagarna blir mer korta. |
| 0.82 | 0.48 | 0.35 | Jag vet ärligt inte vad jag vill studera för, men jag tänker att det kommer lösa sig själv om jag bara börjar någonstans. |
| 0.78 | 0.33 | 0.35 | Jag förstå inte. |
| 0.78 | 0.38 | 0.4 | Har du sett mitt nya cykel? |
| 0.77 | 0.58 | 0.4 | Hej! Jag skriver för att fråga om ni har lägenheten på Storgatan kvar fortfarande. Jag är intresserad av och kan komma på visning när som helst under veckan. |
| 0.77 | 0.37 | 0.4 | De nya grannar verkar trevliga. |
| 0.76 | 0.41 | 0.45 | Uppsatsen ska vara inlämnat senast fredag klockan tolv. |
| 0.75 | 0.95 | 0.35 | Vem ägar den här cykeln? |
| 0.74 | 0.41 | 0.4 | Fönstren är smutsig. |
| 0.73 | 0.32 | 0.4 | Jag tror att hon har aldrig varit i Paris. |
| 0.73 | 0.93 | 0.45 | Det regnade så mycket att vi bestämde att stanna inne. |
| 0.73 | 0.22 | 0.2 | Vi måste köper mjölk och äggar. |
| 0.73 | 0.34 | 0.4 | Jag stannade hemma eftersom jag mådde inte bra. |
| 0.72 | 0.40 | 0.45 | Vi ses i måndag. |
| 0.72 | 0.38 | 0.4 | Vår hus ligger nära skogen. |
| 0.72 | 0.70 | 0.45 | Hon har ont på huvudet. |
| 0.71 | 0.52 | 0.35 | Han frågade ville jag följa med. |
| 0.71 | 0.88 | 0.5 | Företaget planerar att anställa mer utvecklare nästa år. |
| 0.71 | 0.32 | 0.3 | Han kan simmar väldigt bra. |
| 0.71 | 0.33 | 0.35 | Gör ont. |
| 0.71 | 0.43 | 0.4 | Butiken stänger på sex. |
| 0.70 | 0.42 | 0.45 | Jag träffade de på festen. |

## 5. Score by text length (words)

| words | texts | good: mean pred | poor: mean pred |
|---|---|---|---|
| 0–5 | 109 | 0.95 | 0.43 |
| 6–9 | 243 | 0.95 | 0.41 |
| 10–15 | 135 | 0.95 | 0.41 |
| 16–+ | 111 | 0.94 | 0.42 |

In long texts one error is a smaller part of the text; check whether poor scores rise with length.
