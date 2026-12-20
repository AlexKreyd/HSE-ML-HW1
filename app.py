import pickle
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Цена автомобиля", page_icon="🚗")
folder = Path(__file__).parent


@st.cache_resource
def load_model():
    with (folder / "model.pickle").open("rb") as file:
        return pickle.load(file)


@st.cache_data(show_spinner="Загружаю объявления с GitHub…")
def load_train():
    data = pd.read_csv("https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv")
    return data.drop_duplicates(subset=data.columns.drop("selling_price"))


def money(value):
    return f"{value:,.0f} ₹".replace(",", " ")


model = load_model()
try:
    train = load_train()
except OSError:
    st.error("Не удалось загрузить объявления с GitHub. Попробуйте обновить страницу позже.")
    st.stop()

features = train.drop(columns="selling_price")

st.title("Цена подержанного автомобиля")
st.caption("Цены в индийских рупиях по объявлениям о машинах 1983–2020 годов выпуска.")
estimate, batch, stats, weights = st.tabs(["Одна машина", "Из CSV", "Объявления", "Веса модели"])

with estimate:
    name = st.selectbox("Модель и комплектация", features.name.unique())
    car = features[features.name == name].head(1).copy()
    spec = car.iloc[0]
    st.caption(" · ".join(str(spec[k]) for k in ["fuel", "transmission", "engine", "max_power"]
                          if pd.notna(spec[k])))
    left, right = st.columns(2)
    car["year"] = left.number_input("Год выпуска", 1983, 2020, int(spec.year))
    car["km_driven"] = right.number_input("Пробег, км", min_value=0, value=int(spec.km_driven), step=1000)
    owners = {"Первый": "First Owner", "Второй": "Second Owner", "Третий": "Third Owner",
              "Четвёртый и далее": "Fourth & Above Owner", "Тест-драйв": "Test Drive Car"}
    sellers = {"Частное лицо": "Individual", "Дилер": "Dealer", "Trustmark": "Trustmark Dealer"}
    owner = left.selectbox("Владелец", owners, index=list(owners.values()).index(spec.owner))
    seller = right.selectbox("Продавец", sellers, index=list(sellers.values()).index(spec.seller_type))
    car["owner"], car["seller_type"] = owners[owner], sellers[seller]
    st.metric("Прогноз цены", money(model.predict(car)[0]), border=True)
    st.caption("Характеристики взяты из первого объявления этой комплектации. Для своих значений загрузите CSV.")

with batch:
    st.write("Одна строка на машину. Цена для прогноза не нужна.")
    st.download_button("Скачать пример CSV", features.head().to_csv(index=False), "example.csv", "text/csv")
    file = st.file_uploader("Объявления в формате CSV", type="csv")
    if file:
        try:
            cars = pd.read_csv(file)
            missing = features.columns.difference(cars.columns)
            if len(missing):
                st.error("Добавьте столбцы " + ", ".join(missing))
            elif cars.empty:
                st.warning("В файле нет объявлений.")
            elif cars[["year", "km_driven", "name"]].isna().any().any():
                st.error("Укажите год, пробег и название для каждой машины.")
            elif (cars["km_driven"] < 0).any():
                st.error("Пробег не может быть отрицательным.")
            else:
                cars["prediction"] = model.predict(cars[features.columns]).round().astype(int)
                st.dataframe(cars[["name", "year", "prediction"]], hide_index=True)
                st.download_button("Скачать прогнозы", cars.to_csv(index=False), "prices.csv", "text/csv")
        except (ValueError, TypeError, AttributeError):
            st.error("Проверьте кодировку UTF-8, разделитель и значения в столбцах по примеру.")

with stats:
    st.subheader("Цены в обучающей выборке")
    gearbox = st.radio("Коробка передач", ["Все", "Manual", "Automatic"], horizontal=True)
    data = train if gearbox == "Все" else train[train.transmission == gearbox]
    left, right = st.columns(2)
    left.metric("Объявлений", len(data))
    right.metric("Медианная цена", money(data.selling_price.median()))

    bins = (data.selling_price // 100000 * 100).clip(upper=2000)
    counts = bins.value_counts().rename_axis("Цена, тыс. ₹").rename("Машин").reset_index()
    st.bar_chart(counts, x="Цена, тыс. ₹", y="Машин", color="#21786F")
    st.caption("Шаг — 100 тыс. рупий. В последнем столбце все машины от 2 млн рупий.")
    st.subheader("Медианная цена по году выпуска")
    years = data.groupby("year").selling_price.agg(["median", "size"])
    st.line_chart(years[years["size"] >= 5]["median"], x_label="Год выпуска", y_label="Цена, ₹")
    st.caption("Показаны годы, для которых есть хотя бы пять объявлений.")

with weights:
    st.subheader("Коэффициенты Ridge")
    prep, ridge = model[-1].regressor_
    names = prep.get_feature_names_out()
    coef = pd.Series(ridge.coef_, index=names)
    n = len(prep.transformers_[0][2])
    group = st.radio("Признаки", ["Числовые", "Категориальные"], horizontal=True)
    if group == "Числовые":
        coef = coef.iloc[:n]
        st.caption("Вес показывает изменение логарифма цены при росте признака на одно стандартное отклонение.")
    else:
        coef = coef.iloc[n:].sort_values(key=abs, ascending=False).head(15)
        st.caption("15 наибольших по модулю весов. Каждый считается относительно базовой категории.")
    table = coef.rename_axis("Признак").rename("Вес").reset_index()
    chart = alt.Chart(table).mark_bar().encode(
        x="Вес:Q", y=alt.Y("Признак:N", sort="-x", title=None),
        color=alt.condition(alt.datum["Вес"] > 0, alt.value("#21786F"), alt.value("#D77445")),
        tooltip=["Признак", alt.Tooltip("Вес:Q", format=".4f")]
    )
    st.altair_chart(chart, width="stretch")
    st.caption("age_power — произведение возраста машины на мощность. При изменении года или мощности меняется и этот признак.")
