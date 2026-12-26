/* minimal z-buffer triangle rasterizer. zb holds 1/depth (0 = empty). */
#include <math.h>
void raster(int ntri, const float *p /* ntri*9: x,y,invz per vertex */, const int *id,
            int W, int H, float *zb, int *out)
{
    for (int t = 0; t < ntri; t++) {
        const float *a = p + 9*t, *b = a + 3, *c = a + 6;
        if (a[2] <= 0 || b[2] <= 0 || c[2] <= 0) continue;
        float area = (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0]);
        if (fabsf(area) < 1e-9f) continue;
        float ia = 1.0f/area;
        float x0f = fminf(a[0], fminf(b[0], c[0])), x1f = fmaxf(a[0], fmaxf(b[0], c[0]));
        float y0f = fminf(a[1], fminf(b[1], c[1])), y1f = fmaxf(a[1], fmaxf(b[1], c[1]));
        int x0 = (int)floorf(x0f - 0.5f), x1 = (int)ceilf(x1f - 0.5f);
        int y0 = (int)floorf(y0f - 0.5f), y1 = (int)ceilf(y1f - 0.5f);
        if (x0 < 0) x0 = 0;
        if (y0 < 0) y0 = 0;
        if (x1 > W-1) x1 = W-1;
        if (y1 > H-1) y1 = H-1;
        for (int y = y0; y <= y1; y++) {
            float py = y + 0.5f;
            for (int x = x0; x <= x1; x++) {
                float px = x + 0.5f;
                float w0 = ((c[0]-b[0])*(py-b[1]) - (c[1]-b[1])*(px-b[0]))*ia;
                float w1 = ((a[0]-c[0])*(py-c[1]) - (a[1]-c[1])*(px-c[0]))*ia;
                float w2 = 1.0f - w0 - w1;
                if (w0 < -1e-5f || w1 < -1e-5f || w2 < -1e-5f) continue;
                float iz = w0*a[2] + w1*b[2] + w2*c[2];
                int k = y*W + x;
                if (iz > zb[k]) { zb[k] = iz; out[k] = id[t]; }
            }
        }
    }
}
