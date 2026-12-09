# Va ploua mâine?

Fiecare rând este o zi dintr-un oraș din România. Vrei să prezici dacă plouă **a doua zi**.

Datele sunt generate pentru această problemă de antrenament; nu provin din măsurători reale.

## Fișiere

| Fișier | Ce conține |
|---|---|
| `train.csv` | 800 de zile, cu răspunsul în coloana `ploua_maine` |
| `test.csv` | 400 de zile, fără răspuns; pentru ele faci predicții |
| `sample_submission.csv` | Formatul exact al trimiterii, cu `0` peste tot |

## Coloane

| Coloană | Descriere |
|---|---|
| `id` | Identificatorul zilei |
| `temperatura` | Temperatura medie, în °C |
| `umiditate` | Umiditatea aerului, în procente |
| `presiune` | Presiunea atmosferică, în hPa |
| `vant` | Viteza vântului, în km/h |
| `nori` | Cât din cer este acoperit de nori, în procente |
| `ploua_azi` | `1` dacă a plouat în ziua respectivă, altfel `0` |
| `ploua_maine` | Răspunsul: `1` dacă plouă a doua zi, altfel `0` (doar în `train.csv`) |

## Trimiterea

Un fișier CSV cu exact două coloane, `id` și `ploua_maine`, și câte un rând pentru fiecare zi din `test.csv`:

```text
id,ploua_maine
1801,1
1802,0
```
