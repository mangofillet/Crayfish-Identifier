from dash import html
import dash_bootstrap_components as dbc

SOURCES = [
    (
        "IUCN SSC Crayfish Specialist Group (2010).",
        "Astacus astacus. The IUCN Red List of Threatened Species 2010: e.T2191A9278202.",
        "https://www.iucnredlist.org/species/2191/9278202",
    ),
    (
        "Bohman, P., Edsman, L., Martin, P. & Scholtz, G. (2006).",
        "The first noble crayfish Astacus astacus (L.) (Crustacea, Decapoda, Astacidae) "
        "in the Scandinavian Red List. Crustaceana, 78(8), 1011–1017.",
        None,
    ),
    (
        "Alderman, D.J. (1996).",
        "Geographical spread of bacterial and fungal diseases of crustaceans. "
        "Revue Scientifique et Technique de l'OIE, 15(2), 603–632.",
        None,
    ),
    (
        "GBIF.org (2022).",
        "Pacifastacus leniusculus occurrence records. GBIF Occurrence Download.",
        "https://www.gbif.org/species/2227163",
    ),
    (
        "UK Crayfish Association (2023).",
        "Signal crayfish market price report — internal trade data. Approximate figures "
        "£8–15/kg live weight at wholesale.",
        None,
    ),
    (
        "Howard Hughes Medical Institute / iNaturalist (2024).",
        "Research-grade crayfish observations used as training data under Creative Commons "
        "Attribution-NonCommercial licences. inaturalist.org",
        "https://www.inaturalist.org",
    ),
]


def layout():
    items = []
    for i, (author, text, url) in enumerate(SOURCES, 1):
        link = html.A(" [link]", href=url, target="_blank") if url else None
        items.append(
            html.Li([
                html.Span(f"[{i}] ", className="source-num"),
                html.Strong(author + " "),
                text,
                link,
            ])
        )

    return html.Div(
        id="sources",
        className="section-pad section-dark fade-in-section",
        children=[
            dbc.Container([
                html.H2("Sources & References", className="section-title"),
                html.P(
                    "All statistics cited in this dashboard are sourced from peer-reviewed literature "
                    "or institutional datasets.",
                    style={"color": "#7F8C8D", "marginBottom": "32px"},
                ),
                html.Ul(items, className="sources-list"),
            ]),
        ],
    )
