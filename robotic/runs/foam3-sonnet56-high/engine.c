/* One rigid foam piece (a union of boxes) on a table, pushed by the kinematically driven arms.
 *
 * Forces on the piece: gravity, and penalty contacts with Coulomb friction (spring-damper normal
 * force; tangential spring to a stick anchor, clamped at the friction limit, anchor slides when it saturates).
 *   - arm surface points inside the piece (stiffness proportional to the area a point stands for;
 *     force ~ depth^pex; a dent does not fully spring back; buried fingertips have a higher limit)
 *   - points of the piece below the table plane
 * Integrated with semi-implicit Euler. Nothing else touches the piece. */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define NPAR 64
typedef struct { double r[9], p[3]; } Pose;
typedef struct { int active, part, face; double a[3], dmax; } Con;

static void mm(const double *A, const double *B, double *C){ /* C=A*B */
    for(int i=0;i<3;i++)for(int j=0;j<3;j++)C[3*i+j]=A[3*i]*B[j]+A[3*i+1]*B[3+j]+A[3*i+2]*B[6+j];
}
static inline void mv(const double *A,const double *v,double *o){
    o[0]=A[0]*v[0]+A[1]*v[1]+A[2]*v[2]; o[1]=A[3]*v[0]+A[4]*v[1]+A[5]*v[2]; o[2]=A[6]*v[0]+A[7]*v[1]+A[8]*v[2];
}
static inline void mtv(const double *A,const double *v,double *o){
    o[0]=A[0]*v[0]+A[3]*v[1]+A[6]*v[2]; o[1]=A[1]*v[0]+A[4]*v[1]+A[7]*v[2]; o[2]=A[2]*v[0]+A[5]*v[1]+A[8]*v[2];
}
static void axis_rot(const double *a,double th,double *R){
    double c=cos(th),s=sin(th),x=a[0],y=a[1],z=a[2],C=1-c;
    R[0]=c+x*x*C; R[1]=x*y*C-z*s; R[2]=x*z*C+y*s;
    R[3]=y*x*C+z*s; R[4]=c+y*y*C; R[5]=y*z*C-x*s;
    R[6]=z*x*C-y*s; R[7]=z*y*C+x*s; R[8]=c+z*z*C;
}
/* frames 0..6 of one arm */
static void fk(const double *base /*R9,p3*/, const double *axes, const double *offs, const double *q, Pose *out){
    memcpy(out[0].r,base,9*sizeof(double)); memcpy(out[0].p,base+9,3*sizeof(double));
    for(int i=0;i<6;i++){
        double o[3],Ra[9];
        mv(out[i].r,offs+3*i,o);
        for(int k=0;k<3;k++) out[i+1].p[k]=out[i].p[k]+o[k];
        axis_rot(axes+3*i,q[i],Ra);
        mm(out[i].r,Ra,out[i+1].r);
    }
}
static inline int inside_part(const double *P,const double *b){ /* P: lo3 hi3 */
    return b[0]>P[0]&&b[0]<P[3]&&b[1]>P[1]&&b[1]<P[4]&&b[2]>P[2]&&b[2]<P[5];
}
/* is face f of part i exposed at the projection of b? */
static int exposed(int np,const double *parts,int i,int f,const double *b){
    int ax=f>>1; double q[3]={b[0],b[1],b[2]};
    q[ax]= (f&1)? parts[6*i+3+ax]+1e-5 : parts[6*i+ax]-1e-5;
    for(int j=0;j<np;j++) if(j!=i && inside_part(parts+6*j,q)) return 0;
    return 1;
}
static inline double face_depth(const double *P,int f,const double *b){
    int ax=f>>1; return (f&1)? P[3+ax]-b[ax] : b[ax]-P[ax];
}

/* Finger travel from the recorded gripper opening: the finger shapes (side = +1 or -1) slide along the
 * gripper's y axis. grip: nsteps x 2 (left, right) in metres, NULL while both grippers stay closed. */
static const double *G_grip=0;
static const int *G_side=0;
void set_gripper(const double *grip, const int *side){ G_grip=grip; G_side=side; }

int simulate(
    int nsteps, double dt, const double *q /* nsteps x 12 */,
    const double *base /* 2 x 12 */, const double *axes /* 6x3 */, const double *offs /* 6x3 */,
    int nshape, const int *sh_arm, const int *sh_frame, const int *sh_start /* nshape+1 */,
    const int *sh_mat, const double *sh_sphere /* nshape x 4 */,
    const double *pts /* npt x 3, link frame */, const double *area /* npt */,
    int nparts, const double *parts /* nparts x 6, body frame */,
    int ntab, const double *tab /* ntab x 7: point, outward normal (body frame), area weight */,
    const double *par, const double *pose0 /* origin3, rot9 */,
    int nout, const int *out_step, double *out_pos /* nout x 3 */, double *out_rot /* nout x 9 */,
    double *out_force /* nout x 3: |F_left|, |F_right|, table Fz */)
{
    const double mass=par[0], *I=par+1, *com=par+4;
    const double mu_tab=par[7], mu_mat[3]={par[8],par[9],par[10]};
    const double kr=par[11], tau_r=par[12], ktab=par[13], tau_t=par[14], tanr=par[15], zt=par[16], g=9.81;
    const double kscale[3]={1.0, par[17], par[18]};
    const double tan_tab=par[19], pex=par[20];
    const double unload=par[21], plough=par[22];
    int npt=sh_start[nshape];
    Con *con=(Con*)calloc(npt,sizeof(Con)), *tc=(Con*)calloc(ntab,sizeof(Con));
    /* points as structure of arrays; body-frame coordinates of this and the previous step */
    double *px=(double*)malloc(sizeof(double)*npt*3), *py=px+npt, *pz=px+2*npt;
    for(int i=0;i<npt;i++){ px[i]=pts[3*i]; py[i]=pts[3*i+1]; pz[i]=pts[3*i+2]; }
    double *bc=(double*)calloc((size_t)npt*3,sizeof(double)), *bp=(double*)calloc((size_t)npt*3,sizeof(double));
    char *in=(char*)calloc(npt,1);
    char *sh_live=(char*)calloc(nshape,1), *sh_prev=(char*)calloc(nshape,1);
    double lo[3]={1e9,1e9,1e9},hi[3]={-1e9,-1e9,-1e9};
    for(int i=0;i<nparts;i++)for(int k=0;k<3;k++){ if(parts[6*i+k]<lo[k])lo[k]=parts[6*i+k]; if(parts[6*i+3+k]>hi[k])hi[k]=parts[6*i+3+k]; }

    double Rb[9]; memcpy(Rb,pose0+3,sizeof(Rb));
    double x[3], v[3]={0,0,0}, L[3]={0,0,0}, w[3]={0,0,0};
    { double c[3]; mv(Rb,com,c); for(int k=0;k<3;k++) x[k]=pose0[k]+c[k]; }
    Pose cur[2][7], old[2][7];
    fk(base,axes,offs,q,old[0]); fk(base+12,axes,offs,q+6,old[1]);
    int io=0; double Fl=0,Fr=0,Ft=0;
    for(int s=0;s<=nsteps;s++){
        double org[3],c[3]; mv(Rb,com,c); for(int k=0;k<3;k++) org[k]=x[k]-c[k];
        while(io<nout && out_step[io]<=s){
            memcpy(out_pos+3*io,org,3*sizeof(double)); memcpy(out_rot+9*io,Rb,9*sizeof(double));
            out_force[3*io]=Fl; out_force[3*io+1]=Fr; out_force[3*io+2]=Ft; io++;
        }
        if(s==nsteps) break;
        const double *qs=q+12*(size_t)s;
        fk(base,axes,offs,qs,cur[0]); fk(base+12,axes,offs,qs+6,cur[1]);
        double F[3]={0,0,-mass*g}, T[3]={0,0,0};
        double FA[2][3]={{0}};  Ft=0;

        /* arm points against the piece */
        for(int h=0;h<nshape;h++){
            int a=sh_arm[h], fr=sh_frame[h], mat=sh_mat[h];
            const Pose *P=&cur[a][fr], *O=&old[a][fr];
            double sc[3]; mv(P->r,sh_sphere+4*h,sc);
            double off=0, off0=0;                    /* finger travel now and one step ago */
            if(G_grip && G_side[h]){
                off=G_side[h]*G_grip[2*(size_t)s+a]; off0=G_side[h]*G_grip[2*(size_t)(s?s-1:0)+a];
                for(int i=sh_start[h];i<sh_start[h+1];i++) py[i]=pts[3*i+1]+off;
                for(int k=0;k<3;k++) sc[k]+=P->r[3*k+1]*off;
            }
            /* distance of the shape's bounding sphere from the piece's bounding box */
            double dw[3],cb[3]; for(int k=0;k<3;k++) dw[k]=sc[k]+P->p[k]-org[k];
            mtv(Rb,dw,cb);
            double d2=0; for(int k=0;k<3;k++){ double d=fmax(fmax(lo[k]-cb[k],cb[k]-hi[k]),0.0); d2+=d*d; }
            double reach=sh_sphere[4*h+3];
            if(d2>reach*reach){
                if(sh_live[h]){ for(int i=sh_start[h];i<sh_start[h+1];i++) con[i].active=0; sh_live[h]=0; }
                sh_prev[h]=0;
                continue;
            }
            sh_live[h]=1;
            /* point -> body frame: b = M p + t */
            double M[9],t[3],d[3];
            for(int i=0;i<3;i++)for(int j=0;j<3;j++)M[3*i+j]=Rb[i]*P->r[j]+Rb[3+i]*P->r[3+j]+Rb[6+i]*P->r[6+j];
            for(int k=0;k<3;k++) d[k]=P->p[k]-org[k];
            mtv(Rb,d,t);
            const int i0=sh_start[h], i1=sh_start[h+1];
            double *restrict bx=bc, *restrict by=bc+npt, *restrict bz=bc+2*npt;
            for(int i=i0;i<i1;i++){
                double X=M[0]*px[i]+M[1]*py[i]+M[2]*pz[i]+t[0];
                double Y=M[3]*px[i]+M[4]*py[i]+M[5]*pz[i]+t[1];
                double Z=M[6]*px[i]+M[7]*py[i]+M[8]*pz[i]+t[2];
                bx[i]=X; by[i]=Y; bz[i]=Z;
                in[i]=(X>lo[0])&(X<hi[0])&(Y>lo[1])&(Y<hi[1])&(Z>lo[2])&(Z<hi[2]);
            }
            const int had_prev=sh_prev[h]; sh_prev[h]=1;
            for(int i=i0;i<i1;i++){
                if(!in[i]){ con[i].active=0; continue; }
                double b[3]={bx[i],by[i],bz[i]};
                double pb[3]={bp[i],bp[npt+i],bp[2*npt+i]};
                int part=-1,face=-1; double depth=1e9;
                Con *C=&con[i];
                if(C->active && inside_part(parts+6*C->part,b) && exposed(nparts,parts,C->part,C->face,b)){
                    part=C->part; face=C->face; depth=face_depth(parts+6*part,face,b);
                } else {
                    for(int j=0;j<nparts;j++){
                        const double *Pj=parts+6*j;
                        if(!inside_part(Pj,b)) continue;
                        int best=-1; double bd=1e9;
                        /* prefer the face the point came through */
                        if(had_prev && !inside_part(Pj,pb)){
                            double worst=0;
                            for(int f=0;f<6;f++){ double pd=-face_depth(Pj,f,pb); if(pd>worst && exposed(nparts,parts,j,f,b)){worst=pd;best=f;} }
                            if(best>=0) bd=face_depth(Pj,best,b);
                        }
                        if(best<0) for(int f=0;f<6;f++){ double dd=face_depth(Pj,f,b); if(dd<bd && exposed(nparts,parts,j,f,b)){bd=dd;best=f;} }
                        if(best>=0 && bd<depth){depth=bd;part=j;face=best;}
                    }
                }
                if(part<0){ C->active=0; continue; }
                int ax=face>>1; double sgn=(face&1)?1.0:-1.0;
                double n[3]={sgn*Rb[ax],sgn*Rb[3+ax],sgn*Rb[6+ax]}; /* outward normal of the piece */
                double wp[3],wo[3],vp[3],r[3],vrel[3];
                mv(P->r,pts+3*i,wp); mv(O->r,pts+3*i,wo);
                if(off!=0 || off0!=0) for(int k=0;k<3;k++){ wp[k]+=P->r[3*k+1]*off; wo[k]+=O->r[3*k+1]*off0; }
                for(int k=0;k<3;k++){ wp[k]+=P->p[k]; wo[k]+=O->p[k]; vp[k]=(wp[k]-wo[k])/dt; r[k]=wp[k]-x[k]; }
                vrel[0]=vp[0]-(v[0]+w[1]*r[2]-w[2]*r[1]);
                vrel[1]=vp[1]-(v[1]+w[2]*r[0]-w[0]*r[2]);
                vrel[2]=vp[2]-(v[2]+w[0]*r[1]-w[1]*r[0]);
                double vn=vrel[0]*n[0]+vrel[1]*n[1]+vrel[2]*n[2];
                double k=kr*kscale[mat]*area[i];
                double deff=(pex==1.0)? depth : 0.008*pow(depth/0.008,pex); /* foam: F ~ depth^pex */
                if(!C->active || C->part!=part || C->face!=face){
                    C->active=1; C->part=part; C->face=face; C->a[0]=b[0]; C->a[1]=b[1]; C->a[2]=b[2]; C->dmax=0;
                }
                /* crushed foam does not spring back: below the deepest indentation so far the force
                 * falls to zero over a fraction `unload` of that depth (large = fully elastic) */
                if(depth>=C->dmax) C->dmax=depth;
                else if(unload<50.0){
                    double dm=(pex==1.0)? C->dmax : 0.008*pow(C->dmax/0.008,pex);
                    double du=dm*fmax(0.0,1.0-(C->dmax-depth)/(unload*C->dmax));
                    deff=fmin(deff,du);
                }
                double Fn=k*(deff - tau_r*vn*fmin(1.0,depth/0.002));
                if(Fn<=0){ C->a[0]=b[0]; C->a[1]=b[1]; C->a[2]=b[2]; continue; }
                double sb[3]={b[0]-C->a[0],b[1]-C->a[1],b[2]-C->a[2]}; sb[ax]=0;
                double sw[3]; mv(Rb,sb,sw);
                double kt=k*tanr, f[3];
                for(int k2=0;k2<3;k2++) f[k2]=kt*(sw[k2]+tau_r*(vrel[k2]-vn*n[k2]));
                double ft=sqrt(f[0]*f[0]+f[1]*f[1]+f[2]*f[2]), lim=mu_mat[mat]*Fn;
                /* a buried fingertip also has to plough through the walls of its dent */
                if(mat==0) lim+=plough*k*depth;
                if(ft>lim){
                    double sc2=lim/(ft+1e-12);
                    for(int k2=0;k2<3;k2++) f[k2]*=sc2;
                    double sn=sqrt(sb[0]*sb[0]+sb[1]*sb[1]+sb[2]*sb[2]), smax=lim/(kt+1e-12);
                    if(sn>smax){ double u=smax/sn; for(int k2=0;k2<3;k2++) if(k2!=ax) C->a[k2]=b[k2]-sb[k2]*u; }
                }
                for(int k2=0;k2<3;k2++) f[k2]-=Fn*n[k2];
                for(int k2=0;k2<3;k2++){ F[k2]+=f[k2]; FA[a][k2]+=f[k2]; }
                T[0]+=r[1]*f[2]-r[2]*f[1]; T[1]+=r[2]*f[0]-r[0]*f[2]; T[2]+=r[0]*f[1]-r[1]*f[0];
            }
        }

        /* piece against the table */
        for(int i=0;i<ntab;i++){
            const double *tp=tab+7*i;
            double wp[3]; mv(Rb,tp,wp); for(int k=0;k<3;k++) wp[k]+=org[k];
            double depth=zt-wp[2];
            Con *C=&tc[i];
            /* a face point bears in proportion to how much its face looks down */
            double down=-(Rb[6]*tp[3]+Rb[7]*tp[4]+Rb[8]*tp[5]);
            if(depth<=0 || down<=0){ C->active=0; continue; }
            double r[3]={wp[0]-x[0],wp[1]-x[1],wp[2]-x[2]};
            double vel[3]={v[0]+w[1]*r[2]-w[2]*r[1], v[1]+w[2]*r[0]-w[0]*r[2], v[2]+w[0]*r[1]-w[1]*r[0]};
            double kp=ktab*tp[6]*down;
            double Fn=kp*(depth - tau_t*vel[2]);
            if(!C->active){ C->active=1; C->a[0]=wp[0]; C->a[1]=wp[1]; }
            if(Fn<=0){ C->a[0]=wp[0]; C->a[1]=wp[1]; continue; }
            double kt=kp*tan_tab;
            double sx=wp[0]-C->a[0], sy=wp[1]-C->a[1];
            double f[3]={-kt*(sx+tau_t*vel[0]), -kt*(sy+tau_t*vel[1]), Fn};
            double ft=sqrt(f[0]*f[0]+f[1]*f[1]), lim=mu_tab*Fn;
            if(ft>lim){
                double sc2=lim/(ft+1e-12); f[0]*=sc2; f[1]*=sc2;
                double sn=sqrt(sx*sx+sy*sy), smax=lim/(kt+1e-12);
                if(sn>smax){ double u=smax/sn; C->a[0]=wp[0]-sx*u; C->a[1]=wp[1]-sy*u; }
            }
            for(int k=0;k<3;k++) F[k]+=f[k];
            Ft+=Fn;
            T[0]+=r[1]*f[2]-r[2]*f[1]; T[1]+=r[2]*f[0]-r[0]*f[2]; T[2]+=r[0]*f[1]-r[1]*f[0];
        }
        Fl=sqrt(FA[0][0]*FA[0][0]+FA[0][1]*FA[0][1]+FA[0][2]*FA[0][2]);
        Fr=sqrt(FA[1][0]*FA[1][0]+FA[1][1]*FA[1][1]+FA[1][2]*FA[1][2]);

        /* integrate (semi-implicit Euler, momentum form) */
        for(int k=0;k<3;k++){ v[k]+=dt*F[k]/mass; L[k]+=dt*T[k]; }
        double lb[3]; mtv(Rb,L,lb); lb[0]/=I[0]; lb[1]/=I[1]; lb[2]/=I[2]; mv(Rb,lb,w);
        for(int k=0;k<3;k++) x[k]+=dt*v[k];
        double wn=sqrt(w[0]*w[0]+w[1]*w[1]+w[2]*w[2]);
        if(wn>1e-12){
            double a[3]={w[0]/wn,w[1]/wn,w[2]/wn},E[9],Rn[9];
            axis_rot(a,wn*dt,E); mm(E,Rb,Rn); memcpy(Rb,Rn,sizeof(Rb));
        }
        if(!(x[0]*x[0]+x[1]*x[1]+x[2]*x[2]<100.0)){ /* diverged */
            free(con);free(tc);free(px);free(bc);free(bp);free(in);free(sh_live);free(sh_prev); return 1;
        }
        memcpy(old,cur,sizeof(old));
        { double *tmp=bc; bc=bp; bp=tmp; }
    }
    free(con);free(tc);free(px);free(bc);free(bp);free(in);free(sh_live);free(sh_prev);
    return 0;
}
