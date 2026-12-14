import streamlit as st
import requests
import base64
import pandas as pd

API_URL = "https://smart-industry-api.onrender.com"

st.set_page_config(
    page_title="Foto controle",
    page_icon="📷"
)

st.title("Foto controle")

tab1, tab2 = st.tabs([
    "Pasfoto controleren",
    "Landschap herkennen"
])


# =====================================
# TAB 1: PASFOTO CONTROLEREN
# =====================================

with tab1:

    st.header("Pasfoto controleren")

    foto = st.file_uploader(
        "Kies een pasfoto",
        type=["jpg", "jpeg", "png"],
        key="pasfoto"
    )

    if foto is not None:

        st.image(
            foto,
            caption="Originele pasfoto",
            width=300
        )

        if st.button("Controleer pasfoto"):

            with st.spinner("De pasfoto wordt gecontroleerd..."):

                try:
                    antwoord = requests.post(
                        f"{API_URL}/beoordeel",
                        files={
                            "foto": (
                                foto.name,
                                foto.getvalue(),
                                foto.type
                            )
                        }
                    )

                    if antwoord.status_code == 200:

                        resultaat = antwoord.json()
                        origineel = resultaat["origineel"]

                        st.header("Originele pasfoto")

                        if origineel["abnormaal"]:
                            st.error("De originele pasfoto wijkt af.")
                        else:
                            st.success("De originele pasfoto ziet er normaal uit.")

                        st.write("Score:", origineel["score"])
                        st.write("Grens:", origineel["grens"])

                        st.header("Vervaagde pasfoto")

                        if resultaat["blur_toegepast"]:

                            st.success("Gezicht herkend en vervaagd.")

                            afbeelding_data = resultaat["afbeelding_blurred"]

                            afbeelding_bytes = base64.b64decode(
                                afbeelding_data.split(",", 1)[1]
                            )

                            st.image(
                                afbeelding_bytes,
                                caption="Pasfoto met vervaagd gezicht",
                                width=300
                            )

                            blur = resultaat["blur"]

                            if blur["abnormaal"]:
                                st.error("De vervaagde pasfoto wijkt af.")
                            else:
                                st.success("De vervaagde pasfoto ziet er normaal uit.")

                            st.write("Score:", blur["score"])
                            st.write("Grens:", blur["grens"])

                        else:
                            st.warning(resultaat["reden"])

                    else:
                        st.error("Er ging iets mis.")
                        st.write(antwoord.text)

                except requests.exceptions.ConnectionError:
                    st.error("De API is niet gestart.")

                except Exception as fout:
                    st.error(f"Er ging iets mis: {fout}")


# =====================================
# TAB 2: LANDSCHAP HERKENNEN
# =====================================

with tab2:

    st.header("Landschap herkennen")

    st.write(
        "Upload een kleurenfoto en kies welk landschap "
        "de camera verwacht te zien."
    )

    verwacht = st.selectbox(
        "Welk landschap verwacht je?",
        ["bos", "woestijn", "water"]
    )

    natuur_foto = st.file_uploader(
        "Upload een natuurfoto",
        type=["jpg", "jpeg", "png"],
        key="natuurfoto"
    )

    if natuur_foto is not None:

        st.image(
            natuur_foto,
            caption="Geüploade natuurfoto",
            width=300
        )

        if st.button("Herken landschap"):

            with st.spinner("Het landschap wordt herkend..."):

                try:
                    antwoord = requests.post(
                        f"{API_URL}/kleur",
                        params={"verwacht": verwacht},
                        files={
                            "foto": (
                                natuur_foto.name,
                                natuur_foto.getvalue(),
                                natuur_foto.type
                            )
                        }
                    )

                    if antwoord.status_code == 200:

                        resultaat = antwoord.json()

                        voorspeld = resultaat["landschap"]

                        st.subheader("Resultaat")

                        st.write("Verwacht landschap:", verwacht)
                        st.write("Herkend landschap:", voorspeld)

                        if voorspeld == verwacht:
                            st.success(resultaat["bericht"])
                        else:
                            st.error(resultaat["bericht"])

                        st.subheader("Kleurverdeling")

                        verdeling = resultaat["kleurverdeling"]

                        grafiek_data = pd.DataFrame({
                            "Rood": verdeling[0:16],
                            "Groen": verdeling[16:32],
                            "Blauw": verdeling[32:48]
                        })

                        st.line_chart(grafiek_data)

                        st.subheader("Verschillen per landschap")

                        st.write(resultaat["verschillen"])

                    else:
                        st.error("Er ging iets mis bij het herkennen.")
                        st.write(antwoord.text)

                except requests.exceptions.ConnectionError:
                    st.error("De API is niet gestart.")

                except Exception as fout:
                    st.error(f"Er ging iets mis: {fout}")
