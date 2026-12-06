# Design System
> Streamlit UI defaults + custom card CSS; no full design system exists

## 01 Brand Direction

- Personality: Practical, cinematic, recommendation-focused
- Style keywords: dark-themed, minimal, data-literate, movie-focused
- No corporate branding; the app targets movie enthusiasts who want quick, personalized recommendations

## 02 Color Palette

| Token | Hex | Usage |
|---|---|---|
| base dark | `#0e1117` | Overall app background (config.toml `backgroundColor`) |
| card background | `#14181d` | Recommendation card bg (CARD_CSS `.rec-card`) |
| card border | `#2a2f36` | Recommendation card border (CARD_CSS `.rec-card`) |
| primary accent | `#f5c518` | Accent color (config.toml `primaryColor`) |
| text primary | `#e6edf3` | Main text (config.toml `textColor`) |
| text secondary | `#b7c2cc` | Secondary text/metadata (CARD_CSS `.rec-meta`) |
| muted tag bg | `#22262e` | Tag background (CARD_CSS `.rec-tags span`) |
| muted tag fg | `#9fb0c0` | Tag foreground (CARD_CSS `.rec-tags span`) |
| hover summary | `#8ab4f8` | Details summary color (CARD_CSS `details.rec-details summary`) |
| hover text | `#b7c2cc` | Details text color (CARD_CSS `details.rec-details p`) |

## 03 Typography

| Style | Font | Size | Line height | Weight |
|---|---|---|---|---|
| Title | N/A (Streamlit default) | 14px (`.rec-title`) | 1.25 | 700 |
| Meta | N/A (Streamlit default) | 12px (`.rec-meta`) | — | — |
| Tags | N/A (Streamlit default) | 10px (`.rec-tags span`) | — | — |
| Why reason | N/A (Streamlit default) | 11px (`.rec-why`) | 1.45 | — |
| Caption | N/A (Streamlit default) | Varies | — | — |

_Note: All typography uses Streamlit's default font; no custom font loading or Tailwind/font-stack configuration exists._

## 04 Spacing

| Scale (8px) | Value | Usage |
|---|---|---|
| 4px | 4 | Grid gap variant |
| 8px | 8 | Standard spacing between UI elements |
| 12px | 12 | Margin below card body (`.rec-body padding`) |
| 20px | 20 | Grid gap (CARD_CSS `.rec-grid gap`) |
| 24px | 24 | Sidebar vertical spacing |
| 10px | 10 | Padding inside card body (`.rec-body`) |
| 14px | 14 | Top margin on why section (`.rec-why margin-top`) |

## 05 Radius & Shadows

| Token | Value | Usage |
|---|---|---|
| Card radius | `10px` | `.rec-card border-radius` |
| Card box-shadow (hover) | `0 10px 26px rgba(0,0,0,.5)` | `.rec-card:hover box-shadow` |
| Details summary | N/A | Streamlit default |
| Details text | N/A | Streamlit default |

## 06 Core Components

| Component | File path | Key props | States implemented |
|---|---|---|---|
| Recommendation card | `app/main.py:movie_card_html()` | movie dict, poster URL, query_genres list | hover, selected |
| Result grid | `app/main.py:render_results()` | results list, query_genres | grid layout wrap |
| Movie picker | `app/main.py:pick_movie()` | movies DataFrame, key_prefix | genre pills, search input |
| Quick start pills | `app/main.py:quick_start()` | profiles dict | selected profile |
| Rating slider | `app/main.py:profile_mode()` | 0.5..5.0, step 0.5 | current rating, remove |

## 07 Interactive States

| State | Trigger | Visual change |
|---|---|---|
| Card hover | Mouse over `.rec-card` | `transform: translateY(-4px); box-shadow: 0 10px 26px rgba(0,0,0,.5)` |
| Card click/active | `type="primary"` button | Streamlit primary button styling |
| Pills selected | `st.pills` selection | Streamlit selected pill highlighting |
| Disabled | N/A | No disabled-state components in current UI |
| Empty state | No matching movies | `st.caption("No movies match your filters.")` |
| Error state | Validation failure | `st.error(...)` with artifact fix instruction |
| Warning state | Profile max reached | `st.warning(f"Maximum of {MAX_PROFILE_MOVIES} movies supported.")` |

## 08 Responsive Breakpoints

| Name | Min width | Target device | Layout notes |
|---|---|---|---|
| Mobile | ≤ 640px | Phone | Single column stack; pills full width; smaller slider targets |
| Tablet | 641px — 1024px | Tablet | Two-column grid for cards; pills compact |
| Desktop | > 1024px | Monitor | Auto-fill grid with minmax(180px, 1fr); wide sidebar |

_Note: No CSS media queries exist beyond Streamlit's built-in responsiveness. The CARD_CSS grid uses `auto-fill` with `minmax(180px, 1fr)` which adapts fluidly._

## 09 Accessibility

- Focus rings: Streamlit default focus styles; no custom override
- Color contrast: Dark theme palette meets WCAG AA for large text; small text (< 14px) is borderline — not corrected
- Skip links: None implemented
- ARIA: No explicit aria-labels; streamlit pill/search widget labels provided via `key=` and `label=` params
- Color reliance: `.rec-why` and tag colors are informational only; the "matched_via" text is always present in the card body
- `html.escape()` used on all interpolated values in `movie_card_html()` (titles, overviews, genres, reasons)
- Poster `alt` text uses `html.escape()`-ed title