#include <iostream>
#include <vector>
#include <complex>
#include <cmath>
#include <fstream>
#include <memory>
#include <random>
#include <algorithm>
#include <cassert>
#include <numeric>
#include <iomanip>

using namespace std;
using Complex = complex<double>;
const double PI = 3.14159265358979323846;

//  FFT / IFFT 
vector<Complex> FFT_complex(const vector<Complex>& x) {
    int n = (int)x.size();
    assert(n > 0 && (n & (n - 1)) == 0);
    if (n == 1) return vector<Complex>{x[0]};

    vector<Complex> even(n / 2), odd(n / 2);
    for (int i = 0; i < n / 2; ++i) {
        even[i] = x[2 * i];
        odd[i] = x[2 * i + 1];
    }

    vector<Complex> Fe = FFT_complex(even);
    vector<Complex> Fo = FFT_complex(odd);

    vector<Complex> y(n);
    for (int k = 0; k < n / 2; ++k) {
        Complex t = polar(1.0, -2.0 * PI * k / n) * Fo[k];
        y[k] = Fe[k] + t;
        y[k + n / 2] = Fe[k] - t;
    }
    return y;
}

vector<Complex> IFFT_complex(const vector<Complex>& X) {
    int n = (int)X.size();
    vector<Complex> conjX(n);
    for (int i = 0; i < n; ++i) conjX[i] = conj(X[i]);
    vector<Complex> y = FFT_complex(conjX);
    for (int i = 0; i < n; ++i) y[i] = conj(y[i]) / static_cast<double>(n);
    return y;
}

vector<Complex> toComplex(const vector<double>& v) {
    vector<Complex> res(v.size());
    for (size_t i = 0; i < v.size(); ++i) res[i] = Complex(v[i], 0.0);
    return res;
}

vector<double> toReal(const vector<Complex>& v) {
    vector<double> res(v.size());
    for (size_t i = 0; i < v.size(); ++i) res[i] = real(v[i]);
    return res;
}

class SignalProcessor {
private:
    int N;
public:
    SignalProcessor(int size) : N(size) {
        assert(size > 0 && (size & (size - 1)) == 0);
    }
    int size() const { return N; }

    vector<double> cyclicShift(const vector<double>& v, int shift) const {
        int n = (int)v.size();
        vector<double> result(n, 0.0);
        int s = ((shift % n) + n) % n;
        for (int i = 0; i < n; ++i) result[(i + s) % n] = v[i];
        return result;
    }

    double dotProduct(const vector<double>& a, const vector<double>& b) const {
        assert(a.size() == b.size());
        double r = 0.0;
        for (size_t i = 0; i < a.size(); ++i) r += a[i] * b[i];
        return r;
    }

    vector<double> IFFT_fromFreq(const vector<Complex>& freq) const {
        vector<Complex> timeC = IFFT_complex(freq);
        return toReal(timeC);
    }
};

// Базовые вейвлет преобразования 
class WaveletBase {
protected:
    int N;
    SignalProcessor processor;
public:
    WaveletBase(int size) : N(size), processor(size) {}
    virtual ~WaveletBase() {}

    virtual vector<double> getMotherWavelet(int level, int shift) const = 0;
    virtual vector<double> getFatherWavelet(int level, int shift) const = 0;

    // Общая норма для father
    virtual double getFatherWaveletNorm(int level) const {
        vector<double> w = getFatherWavelet(level, 0);
        double norm = 0.0;
        for (double v : w) norm += v * v;
        return sqrt(norm);
    }

    int size() const { return N; }

    // Нормировка вейвлета
    static double normalizeInPlace(vector<double>& w) {
        double norm = 0.0;
        for (double v : w) norm += v * v;
        if (norm > 0.0) {
            double inv = 1.0 / sqrt(norm);
            for (double& x : w) x *= inv;
        }
        return norm;
    }

    // Скалярные произведения с материнскими или отцовскими (аппроксимация)
    vector<double> analyze(const vector<double>& signal, int level, bool isMother = true) const {
        assert((int)signal.size() == N);
        int blockSize = 1 << level;
        int numCoeffs = N / blockSize;
        vector<double> coeffs(numCoeffs, 0.0);

        for (int k = 0; k < numCoeffs; ++k) {
            vector<double> w = isMother ? getMotherWavelet(level, k) : getFatherWavelet(level, k);
            if (isMother) {
                normalizeInPlace(w);
            }
            else {
                double norm = getFatherWaveletNorm(level);
                if (norm > 0.0) {
                    for (double& x : w) x /= norm;
                }
            }
            coeffs[k] = processor.dotProduct(signal, w);
        }
        return coeffs;
    }

    // Частичная реконструкция (аппроксимация)
    vector<double> partialReconstruction(const vector<double>& signal, int level) const {
        int blockSize = 1 << level;
        int numCoeffs = N / blockSize;
        double norm = getFatherWaveletNorm(level);

        vector<vector<double>> basis(numCoeffs);
        for (int k = 0; k < numCoeffs; ++k) {
            basis[k] = getFatherWavelet(level, k);
            if (norm > 0.0) {
                for (double& x : basis[k]) x /= norm;
            }
        }

        vector<double> coeffs(numCoeffs, 0.0);
        for (int k = 0; k < numCoeffs; ++k) coeffs[k] = processor.dotProduct(signal, basis[k]);

        vector<double> recon(N, 0.0);
        for (int k = 0; k < numCoeffs; ++k) {
            double c = coeffs[k];
            for (int i = 0; i < N; ++i) recon[i] += c * basis[k][i];
        }
        return recon;
    }
};

// Haar
class HaarWavelet : public WaveletBase {
public:
    HaarWavelet(int size) : WaveletBase(size) {}

    vector<double> getMotherWavelet(int level, int shift) const override {
        vector<double> w(N, 0.0);
        int block = 1 << level;
        int start = shift * block;
        int half = block / 2;
        for (int i = 0; i < half; ++i) w[(start + i) % N] = 1.0;
        for (int i = half; i < block; ++i) w[(start + i) % N] = -1.0;
        return w;
    }

    vector<double> getFatherWavelet(int level, int shift) const override {
        vector<double> w(N, 0.0);
        int block = 1 << level;
        int start = shift * block;
        for (int i = 0; i < block; ++i) w[(start + i) % N] = 1.0;
        return w;
    }

    double getFatherWaveletNorm(int level) const override {
        int block = 1 << level;
        return sqrt(static_cast<double>(block));
    }
};

// Shannon
class ShannonWavelet : public WaveletBase {
public:
    ShannonWavelet(int size) : WaveletBase(size) {}

    vector<double> getMotherWavelet(int level, int shift) const override {
        vector<double> w(N, 0.0);
        int L = 1 << level;
        int shiftSamples = shift * (N / L);

        // Частотные параметры для вейвлета Шеннона
        double fc_low = static_cast<double>(N) / (2.0 * L);
        double fc_high = static_cast<double>(N) / L;

        for (int n = 0; n < N; ++n) {
            double t = static_cast<double>(n - shiftSamples);

            if (fabs(t) < 1e-10) {
                w[n] = (fc_high - fc_low) / (PI);
            }
            else {
                double term1 = sin(2.0 * PI * fc_high * t / N);
                double term2 = sin(2.0 * PI * fc_low * t / N);
                w[n] = (term1 - term2) / (PI * t);
            }

            // Оконная функция для локализации (опционально)
            if (fabs(t) > N / 4) {
                w[n] = 0.0;
            }
        }

        return w;
    }

    vector<double> getFatherWavelet(int level, int shift) const override {
        vector<double> w(N, 0.0);
        int L = 1 << level;
        int shiftSamples = shift * (N / L);

        // Масштабирующая функция Шеннона
        double fc = static_cast<double>(N) / (2.0 * L);

        for (int n = 0; n < N; ++n) {
            double t = static_cast<double>(n - shiftSamples);

            if (fabs(t) < 1e-10) {
                w[n] = 2.0 * fc / N;
            }
            else {
                w[n] = sin(2.0 * PI * fc * t / N) / (PI * t);
            }

            // Оконная функция
            if (fabs(t) > N / 4) {
                w[n] = 0.0;
            }
        }

        return w;
    }
};

// Daubechies D6
class DaubechiesWavelet : public WaveletBase {
private:
    const vector<double> h = {
        0.3326705529500826,
        0.8068915093110928,
        0.4598775021184915,
        -0.1350110200102546,
        -0.08544127388202666,
        0.03522629188570953
    };
public:
    DaubechiesWavelet(int size) : WaveletBase(size) {}

    vector<double> highpassFromLowpass(const vector<double>& low) const {
        int m = (int)low.size();
        vector<double> g(m);
        for (int k = 0; k < m; ++k) {
            g[k] = ((k % 2 == 0) ? 1.0 : -1.0) * low[m - 1 - k];
        }
        return g;
    }

    vector<double> getMotherWavelet(int level, int shift) const override {
        int step = 1 << level;
        vector<double> w(N, 0.0);
        vector<double> g = highpassFromLowpass(h);

        for (size_t i = 0; i < g.size(); ++i) {
            int pos = (shift * step + (int)i) % N;
            w[pos] = g[i];
        }
        return w;
    }

    vector<double> getFatherWavelet(int level, int shift) const override {
        int step = 1 << level;
        vector<double> w(N, 0.0);

        for (size_t i = 0; i < h.size(); ++i) {
            int pos = (shift * step + (int)i) % N;
            w[pos] = h[i];
        }
        return w;
    }

    double getFatherWaveletNorm(int level) const override {
        int step = 1 << level;
        return sqrt(static_cast<double>(step));
    }
};


vector<double> generateSignal(int N, double A, double B, double omega1, double omega2, std::mt19937& rng) {
    vector<double> s(N, 0.0);
    std::normal_distribution<double> nd(0.0, 0.05);

    for (int j = 0; j < N; ++j) {
        if ((j >= N / 4 && j <= N / 2) || (j > 3 * N / 4 && j < N)) {
            s[j] = A + B * cos(2.0 * PI * omega2 * j / N);
        } else {
            s[j] = 0.0;
        }
        s[j] += nd(rng);
    }
    return s;
}

vector<double> generateIdealSignal(int N, double A, double B, double omega1, double omega2) {
    vector<double> s(N, 0.0);
    for (int j = 0; j < N; ++j) {
        if ((j >= N / 4 && j <= N / 2) || (j > 3 * N / 4 && j < N)) {
            s[j] = A + B * cos(2.0 * PI * omega2 * j / N);
        }
    }
    return s;
}

void saveToFile(const vector<double>& data, const string& filename) {
    ofstream f(filename);
    if (!f.is_open()) {
        cerr << "Не удалось открыть файл: " << filename << "\n";
        return;
    }
    f << fixed << setprecision(10);
    for (size_t i = 0; i < data.size(); ++i) {
        f << i << " " << data[i] << "\n";
    }
    f.close();
}

void saveCoefficients(const vector<double>& psi, const vector<double>& phi,
    const string& filename) {
    ofstream f(filename);
    if (!f.is_open()) {
        cerr << "Не удалось открыть файл: " << filename << "\n";
        return;
    }
    f << fixed << setprecision(10);
    f << "k,psi,phi\n";
    int M = min(psi.size(), phi.size());
    for (int k = 0; k < M; ++k) {
        f << k << "," << psi[k] << "," << phi[k] << "\n";
    }
    f.close();
}

// RMS
double computeRMS(const vector<double>& v) {
    if (v.empty()) return 0.0;
    double s = 0.0;
    for (double x : v) s += x * x;
    return sqrt(s / v.size());
}

// RMSE между двумя сигналами
double computeRMSE(const vector<double>& a, const vector<double>& b) {
    assert(a.size() == b.size());
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double diff = a[i] - b[i];
        s += diff * diff;
    }
    return sqrt(s / a.size());
}

struct FilterResult {
    string name;
    double error_filtered;
    double error_original;
    double improvement_percent;
    double jump_preservation;
    double max_coeff_zeroed;
};

FilterResult process_filter_level2(WaveletBase& wv, const vector<double>& signal,
    const vector<double>& ideal, const string& name,
    int toZeroCount = 40) {
    FilterResult result;
    result.name = name;

    int level = 2;
    vector<double> psi2 = wv.analyze(signal, level, true);
    vector<double> phi2 = wv.analyze(signal, level, false);

    int M = (int)psi2.size();

    cout << "\n[" << name << "] Анализ коэффициентов psi_{-2,k}:\n";
    cout << "  Всего коэффициентов: " << M << "\n";

    double avg_abs = accumulate(psi2.begin(), psi2.end(), 0.0,
        [](double s, double x) { return s + fabs(x); }) / M;
    cout << "  Средняя величина |psi|: " << avg_abs << "\n";

    // Выбираем коэффициенты с наибольшей амплитудой для обнуления
    vector<pair<double, int>> abs_idx;
    abs_idx.reserve(M);
    for (int k = 0; k < M; ++k) {
        abs_idx.emplace_back(fabs(psi2[k]), k);
    }

    // Сортируем по убыванию амплитуды
    sort(abs_idx.begin(), abs_idx.end(),
        [](const pair<double, int>& a, const pair<double, int>& b) {
            return a.first > b.first;
        });

    // Обнуляем выбранные коэффициенты
    vector<double> psi2_filtered = psi2;
    int cnt = min(toZeroCount, M);
    vector<int> zeroIdx;
    for (int i = 0; i < cnt; ++i) {
        int idx = abs_idx[i].second;
        psi2_filtered[idx] = 0.0;
        zeroIdx.push_back(idx);
    }

    result.max_coeff_zeroed = abs_idx[0].first;

    cout << "  Обнулено " << cnt << " коэффициентов с наибольшей амплитудой\n";
    cout << "  Максимальный обнуленный коэффициент: " << result.max_coeff_zeroed << "\n";

    // Сохраняем оригинальные и отфильтрованные коэффициенты
    saveCoefficients(psi2, phi2, name + "_level2_coefficients_original.csv");
    saveCoefficients(psi2_filtered, phi2, name + "_level2_coefficients_filtered.csv");

    //  Восстановление
    // 1. Восстанавливаем сигнал только по phi коэффициентам уровня 2
    int blockSize = 1 << level;
    int numCoeffs = wv.size() / blockSize;

    vector<double> P2_recon(wv.size(), 0.0);

    // Добавляем phi компоненты
    for (int k = 0; k < numCoeffs; ++k) {
        vector<double> phi_basis = wv.getFatherWavelet(level, k);
        double norm = wv.getFatherWaveletNorm(level);
        if (norm > 0.0) {
            for (double& x : phi_basis) x /= norm;
        }
        double coeff = phi2[k];
        for (int i = 0; i < wv.size(); ++i) {
            P2_recon[i] += coeff * phi_basis[i];
        }
    }

    // 2. Добавляем фильтрованные psi компоненты уровня 2
    for (int k = 0; k < numCoeffs; ++k) {
        if (psi2_filtered[k] != 0.0) {
            vector<double> psi_basis = wv.getMotherWavelet(level, k);
            WaveletBase::normalizeInPlace(psi_basis);
            double coeff = psi2_filtered[k];
            for (int i = 0; i < wv.size(); ++i) {
                P2_recon[i] += coeff * psi_basis[i];
            }
        }
    }

    // 3. Строим P₁(z) = P_{-1} из P_{-2}
    vector<double> P1 = wv.partialReconstruction(P2_recon, 1);

    saveToFile(P1, name + "_P1_filtered.txt");

    //  Анализ результатов
    // Вычисляем ошибки
    result.error_filtered = computeRMSE(P1, ideal);
    result.error_original = computeRMSE(signal, ideal);

    if (result.error_original > 0.0) {
        result.improvement_percent = (result.error_original - result.error_filtered)
            / result.error_original * 100.0;
    }
    else {
        result.improvement_percent = 0.0;
    }

    cout << "  Ошибка восстановления P₁:\n";
    cout << "    RMSE(P₁, идеал) = " << result.error_filtered << "\n";
    cout << "    RMSE(исходный, идеал) = " << result.error_original << "\n";
    cout << "    Улучшение: " << result.improvement_percent << "%\n";

    // 3. Анализ сохранения структуры сигнала
    // Проверяем, насколько хорошо восстановлены скачки
    vector<double> diff_P1(wv.size() - 1);
    vector<double> diff_ideal(wv.size() - 1);
    for (int i = 0; i < wv.size() - 1; ++i) {
        diff_P1[i] = fabs(P1[i + 1] - P1[i]);
        diff_ideal[i] = fabs(ideal[i + 1] - ideal[i]);
    }

    // Находим максимумы производных (скачки)
    double max_diff_P1 = *max_element(diff_P1.begin(), diff_P1.end());
    double max_diff_ideal = *max_element(diff_ideal.begin(), diff_ideal.end());

    if (max_diff_ideal > 0.0) {
        result.jump_preservation = max_diff_P1 / max_diff_ideal * 100.0;
    }
    else {
        result.jump_preservation = 0.0;
    }

    cout << "  Анализ скачков:\n";
    cout << "    Макс. скачок в идеале: " << max_diff_ideal << "\n";
    cout << "    Макс. скачок в P₁: " << max_diff_P1 << "\n";
    cout << "    Сохранение скачков: " << result.jump_preservation << "%\n";

    return result;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    // Параметры из задания
    int n = 11;   
    int N = 1 << n;
    double A = 2.51;
    double B = 0.22;
    double omega1 = 2.0;
    double omega2 = 183.0;

    std::mt19937 rng(12345);

    cout << "Кратномасштабный вейвлет-анализ\n";
    cout << "Параметры:\n";
    cout << "  n = " << n << " (N = 2^n = " << N << ")\n";
    cout << "  A = " << A << ", B = " << B << "\n";
    cout << "  ω₁ = " << omega1 << ", ω₂ = " << omega2 << "\n\n";

    // Генерируем сигнал согласно заданию
    vector<double> signal(N, 0.0);
    std::normal_distribution<double> nd(0.0, 0.05);

    for (int j = 0; j < N; ++j) {
        if ((j >= N / 4 && j <= N / 2) || (j > 3 * N / 4 && j < N)) {
            signal[j] = A + B * cos(2.0 * PI * omega2 * j / N);
        }
        else {
            signal[j] = 0.0;
        }
        signal[j] += nd(rng);
    }

    // Идеальный сигнал (без шума)
    vector<double> ideal_signal(N, 0.0);
    for (int j = 0; j < N; ++j) {
        if ((j >= N / 4 && j <= N / 2) || (j > 3 * N / 4 && j < N)) {
            ideal_signal[j] = A + B * cos(2.0 * PI * omega2 * j / N);
        }
    }

    saveToFile(signal, "original_signal.txt");
    saveToFile(ideal_signal, "ideal_signal.txt");

    // Создаем вейвлет-базисы
    HaarWavelet haar(N);
    ShannonWavelet shannon(N);
    DaubechiesWavelet daubechies(N);

    // Сохраняем psi/phi коэффициенты и частичные реконструкции
    vector<pair<string, WaveletBase*>> wavelets = {
        {"Haar", &haar},
        {"Shannon", &shannon},
        {"DaubechiesD6", &daubechies}
    };

    cout << "\n" << string(60, '=') << "\n";
    cout << "ЭТАП 1-4: Кратномасштабный анализ\n";
    cout << string(60, '=') << "\n";

    for (auto& p : wavelets) {
        string name = p.first;
        WaveletBase* wv = p.second;
        cout << "\n=== " << name << " ===\n";

        for (int level = 1; level <= 4; ++level) {
            vector<double> psi = wv->analyze(signal, level, true);
            saveToFile(psi, name + "_psi_level" + to_string(level) + ".txt");
            cout << "  Уровень " << level << ": сохранено " << psi.size() << " коэффициентов psi\n";
        }

        vector<double> phi4 = wv->analyze(signal, 4, false);
        saveToFile(phi4, name + "_phi_level4.txt");
        cout << "  Уровень 4: сохранено " << phi4.size() << " коэффициентов phi\n";

        for (int level = 1; level <= 3; ++level) {
            vector<double> rec = wv->partialReconstruction(signal, level);
            saveToFile(rec, name + "_P_minus" + to_string(level) + ".txt");

            vector<double> resid(N);
            for (int i = 0; i < N; ++i) resid[i] = signal[i] - rec[i];
            saveToFile(resid, name + "_resid_P_minus" + to_string(level) + ".txt");

            double rms_resid = computeRMS(resid);
            cout << "  P_-" << level << ": RMS(остаток)=" << rms_resid << "\n";
        }
    }

    return 0;
}
