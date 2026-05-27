// Это и есть наша обученная модель — в чистом C++.
// 11 чисел, скопированных из weights.json. Никакого Python, никакого ML-фреймворка.
//
// Эта функция даст БУКВАЛЬНО ТОТ ЖЕ ОТВЕТ, что и ml_predict.py.
// Это и есть production-инференс ML. ML — это просто C++ с числами из данных.

#include <cmath>
#include <cstring>

namespace transit_detector {

// Веса, выученные градиентным спуском на 1000 размеченных отгрузках.
// Их написал не человек — их написал алгоритм по данным.
static const double W_DAYS    = -4.322;   // вес для days/30
static const double B         = +1.436;   // bias

// Веса для one-hot cargo (порядок зафиксирован)
static const char* CARGO_NAMES[] = {
    "электроника", "бытовая техника", "автозапчасти",
    "металлопрокат", "удобрения", "химия",
    "зерно", "мука", "лес"
};
static const double W_CARGO[] = {
    +1.603,  // электроника
    +1.309,  // бытовая техника
    +1.385,  // автозапчасти
    +0.494,  // металлопрокат
    +0.267,  // удобрения
    +0.750,  // химия
    -1.470,  // зерно
    -1.360,  // мука
    -1.542,  // лес
};
constexpr int N_CARGO = sizeof(W_CARGO) / sizeof(W_CARGO[0]);

inline double sigmoid(double z) {
    return 1.0 / (1.0 + std::exp(-z));
}

// Возвращает вероятность того, что отгрузка — скрытый транзит.
// Если cargo неизвестен — возвращает -1.
double predict_probability(int days, const char* cargo) {
    int cargo_idx = -1;
    for (int i = 0; i < N_CARGO; ++i) {
        if (std::strcmp(CARGO_NAMES[i], cargo) == 0) {
            cargo_idx = i;
            break;
        }
    }
    if (cargo_idx < 0) return -1.0;

    double z = B + W_DAYS * (days / 30.0) + W_CARGO[cargo_idx];
    return sigmoid(z);
}

bool is_hidden_transit(int days, const char* cargo, double cutoff = 0.5) {
    double p = predict_probability(days, cargo);
    return p > cutoff;
}

} // namespace transit_detector

// === ТО ЕСТЬ ===
// "ML-модель" в проде — это вот эти 11 чисел сверху + 3 функции.
// Никакой "магии", никакого Python, никакого GPU. Чистый C++.
// Тренировка делается ОТДЕЛЬНО, обычно раз в неделю/месяц,
// и её результат — обновление этих 11 чисел.
