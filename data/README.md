# Data

The earthquake records are not redistributed here. They come from the AFAD (Disaster and Emergency Management Authority, Türkiye) event service:

- https://deprem.afad.gov.tr/event-instrumental

Select events with magnitude 2.5 or larger, from 2023-02-06 01:17:32 to 2024-02-06 01:17:32 UTC, in the provinces Adana, Adıyaman, Diyarbakır, Elazığ, Gaziantep, Hatay, Kahramanmaraş, Kilis, Malatya, Osmaniye and Şanlıurfa. The extract used in the paper has 9,403 events. AFAD may revise its catalogue, so a new download can differ slightly.

Save the events as `data/afad_2023_11il_m25.csv` (UTF-8, comma-separated) with at least these columns:

| Column | Content |
|---|---|
| `eventDate` | origin time in UTC, to the second (`YYYY-MM-DD HH:MM:SS`) |
| `magnitude` | reported magnitude |
| `analysisProvince` | province name, spelled as above |

Then run `python data/build_interevent.py`, which writes the 9,355 gaps longer than one second.
