// =============================================================================
//  hil_link.cpp -- PC side of the hardware-in-the-loop test (Windows, Win32 COM)
//  see hil_link.h and board/README.md
// =============================================================================
#include <windows.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include "hil_link.h"

#define HIL_BAUD 1000000

static HANDLE port = INVALID_HANDLE_VALUE;

static void fail(const char *msg)
{
    fprintf(stderr, "\nHIL ERROR: %s\n", msg);
    exit(2);
}

static void put(const void *buf, DWORD n)
{
    DWORD done = 0;
    if (!WriteFile(port, buf, n, &done, NULL) || done != n) fail("serial write failed");
}

static void get(void *buf, DWORD n)
{
    DWORD got = 0;
    char *p = (char *)buf;
    while (got < n) {
        DWORD k = 0;
        if (!ReadFile(port, p + got, n - got, &k, NULL)) fail("serial read failed");
        if (k == 0) fail("timeout waiting for the board (bitstream loaded? right COM port?)");
        got += k;
    }
}

static void open_port()
{
    const char *name = getenv("DPD_COM");
    if (!name || !*name) fail("set DPD_COM to the board's serial port, e.g.  set DPD_COM=COM4");
    char path[64];
    snprintf(path, sizeof path, "\\\\.\\%s", name);
    port = CreateFileA(path, GENERIC_READ | GENERIC_WRITE, 0, NULL, OPEN_EXISTING, 0, NULL);
    if (port == INVALID_HANDLE_VALUE) fail("cannot open the serial port named in DPD_COM");

    DCB dcb;
    memset(&dcb, 0, sizeof dcb);
    dcb.DCBlength = sizeof dcb;
    GetCommState(port, &dcb);
    dcb.BaudRate = HIL_BAUD; dcb.ByteSize = 8; dcb.Parity = NOPARITY; dcb.StopBits = ONESTOPBIT;
    dcb.fBinary = TRUE; dcb.fParity = FALSE;
    dcb.fOutxCtsFlow = FALSE; dcb.fOutxDsrFlow = FALSE; dcb.fDtrControl = DTR_CONTROL_ENABLE;
    dcb.fRtsControl = RTS_CONTROL_ENABLE; dcb.fOutX = FALSE; dcb.fInX = FALSE;
    if (!SetCommState(port, &dcb)) fail("cannot set 1 Mbaud on the serial port");
    SetupComm(port, 1 << 16, 1 << 16);

    COMMTIMEOUTS to;
    memset(&to, 0, sizeof to);
    to.ReadIntervalTimeout        = 0;
    to.ReadTotalTimeoutMultiplier = 1;      // ms per byte (10 us needed at 1 Mbaud)
    to.ReadTotalTimeoutConstant   = 3000;   // covers the ~70 ms estimator run with margin
    to.WriteTotalTimeoutConstant  = 5000;
    SetCommTimeouts(port, &to);
    PurgeComm(port, PURGE_RXCLEAR | PURGE_TXCLEAR);

    char r[4];
    put("P", 1);
    get(r, 4);
    if (memcmp(r, "DPD1", 4) != 0) fail("board did not answer the ping with DPD1");
    printf("[HIL] board found on %s (1 Mbaud)\n", name);
}

static void hdr(char c, int sel, int addr, int cnt)
{
    unsigned char h[6] = { (unsigned char)c, (unsigned char)sel,
                           (unsigned char)(addr & 255), (unsigned char)(addr >> 8),
                           (unsigned char)(cnt & 255),  (unsigned char)(cnt >> 8) };
    put(h, 6);
}

static void write_mem(int sel, int cnt, int nb, const unsigned char *data)
{
    hdr('W', sel, 0, cnt);
    put(data, (DWORD)(cnt * nb));
    char k;
    get(&k, 1);
    if (k != 'K') fail("board did not acknowledge a memory write");
}

static void read_mem(int sel, int cnt, int nb, unsigned char *data)
{
    hdr('R', sel, 0, cnt);
    get(data, (DWORD)(cnt * nb));
}

static unsigned int run(int mode, unsigned int gain_raw)
{
    unsigned char s[4] = { 'S', (unsigned char)mode, (unsigned char)(gain_raw & 255),
                           (unsigned char)(gain_raw >> 8) };
    put(s, 4);
    unsigned char d[5];
    get(d, 5);
    if (d[0] != 'D') fail("board did not report the end of a dpd_top run");
    return d[1] | (d[2] << 8) | (d[3] << 16) | ((unsigned int)d[4] << 24);
}

// ------------------------------------------------------------------ statistics
static int    n_calls = 0, n_dac_frames = 0, n_dac_exact = 0;
static long   dac_bad_total = 0;
static int    dac_maxdiff = 0;
static double coef_maxrel = 0;
static bool   stat_ok = true;
static const char *mode_name[4] = { "TX_BYPASS", "TX_DPD", "ADAPT", "RESET" };

void hil_dpd_top(int mode, gain_t tx_gain, ap_uint<8> tx_bytes[NBYTES],
                 dac_t dac_out[NIF], adc_t adc_in[NIF],
                 bb_t mon_x_i[NBB], bb_t mon_x_q[NBB],
                 bb_t mon_z_i[NBB], bb_t mon_z_q[NBB],
                 bb_t mon_y_i[NBB], bb_t mon_y_q[NBB],
                 float mon_coef[2 * DPD_P], float mon_stat[4])
{
    static dac_t gold_dac[NIF];
    static float gold_coef[2 * DPD_P], gold_stat[4];
    static unsigned char buf[2 * NIF];

    if (port == INVALID_HANDLE_VALUE) open_port();
    n_calls++;

    // 1. golden C model (also produces x / z / y monitors for the metrics)
    dpd_top(mode, tx_gain, tx_bytes, gold_dac, adc_in, mon_x_i, mon_x_q, mon_z_i, mon_z_q,
            mon_y_i, mon_y_q, gold_coef, gold_stat);

    // 2. same call on the FPGA
    const bool tx = (mode == MODE_TX_DPD || mode == MODE_TX_BYPASS);
    if (tx) {
        for (int i = 0; i < NBYTES; i++) buf[i] = (unsigned char)tx_bytes[i].to_uint();
        write_mem(0, NBYTES, 1, buf);
    }
    if (mode == MODE_ADAPT) {
        for (int n = 0; n < NIF; n++) {
            unsigned int v = adc_in[n].range(15, 0).to_uint();
            buf[2 * n] = v & 255; buf[2 * n + 1] = (v >> 8) & 255;
        }
        write_mem(2, NIF, 2, buf);
    }
    unsigned int cycles = run(mode, tx_gain.range(15, 0).to_uint());

    // 3. read back, compare, hand the FPGA results to the caller
    char line[160];
    snprintf(line, sizeof line, "[HIL] call %2d %-9s %9u cycles = %7.2f ms @100 MHz",
             n_calls, mode_name[mode & 3], cycles, cycles * 1e-5);
    printf("%s", line);
    if (tx) {
        read_mem(1, NIF, 2, buf);
        int bad = 0, maxd = 0;
        for (int n = 0; n < NIF; n++) {
            short hw = (short)(buf[2 * n] | (buf[2 * n + 1] << 8));
            short gd = (short)gold_dac[n].range(15, 0).to_uint();
            dac_out[n].range(15, 0) = (unsigned short)hw;
            if (hw != gd) { bad++; int d = std::abs(hw - gd); if (d > maxd) maxd = d; }
        }
        n_dac_frames++;
        if (bad == 0) n_dac_exact++;
        dac_bad_total += bad;
        if (maxd > dac_maxdiff) dac_maxdiff = maxd;
        printf(" | DAC vs C model: %s", bad ? "" : "bit-exact");
        if (bad) printf("%d/%d differ, max %d LSB", bad, NIF, maxd);
    }
    unsigned char cb[8 * DPD_P], sb[16];
    read_mem(3, 2 * DPD_P, 4, cb);
    read_mem(4, 4, 4, sb);
    memcpy(mon_coef, cb, sizeof cb);
    memcpy(mon_stat, sb, sizeof sb);
    double cmax = 0, cnorm = 0;
    for (int p = 0; p < 2 * DPD_P; p++) {
        cmax = std::max(cmax, (double)std::fabs(mon_coef[p] - gold_coef[p]));
        cnorm = std::max(cnorm, (double)std::fabs(gold_coef[p]));
    }
    double crel = cnorm > 0 ? cmax / cnorm : cmax;
    if (crel > coef_maxrel) coef_maxrel = crel;
    if (mon_stat[0] != gold_stat[0] || mon_stat[3] != gold_stat[3]) stat_ok = false;
    printf(" | coef diff %.1e\n", crel);
}

bool hil_report()
{
    printf("\n[HIL] %d dpd_top calls on the FPGA. DAC frames bit-exact vs C model: %d/%d",
           n_calls, n_dac_exact, n_dac_frames);
    if (dac_bad_total) printf(" (max %d LSB)", dac_maxdiff);
    printf("; coefficients max rel. diff %.1e; delay/valid %s\n", coef_maxrel,
           stat_ok ? "identical" : "DIFFERENT");
    // the fixed-point TX path must be bit-exact; float estimator results may differ in
    // the last bits (IEEE ops, same order) -> small coefficient differences are allowed
    return stat_ok && coef_maxrel < 1e-3 && (n_dac_exact == n_dac_frames || dac_maxdiff <= 4);
}
