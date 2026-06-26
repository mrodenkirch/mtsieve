/* AlternatingFactorial.cpp -- (C) Mark Rodenkirch, July 2017

   This program is free software; you can redistribute it and/or modify
   it under the terms of the GNU General Public License as published by
   the Free Software Foundation; either version 2 of the License, or
   (at your option) any later version.
*/

#include <cinttypes>
#include "AlternatingFactorialWorker.h"

#include "../core/MpArithVector.h"

AlternatingFactorialWorker::AlternatingFactorialWorker(uint32_t myId, App *theApp) : Worker(myId, theApp)
{
   ip_AlternatingFactorialApp = (AlternatingFactorialApp *) theApp;
   
   // The thread can't start until initialization is done
   ib_Initialized = true;
}

void  AlternatingFactorialWorker::CleanUp(void)
{
}

void  AlternatingFactorialWorker::TestMegaPrimeChunk(void)
{
   uint64_t  ps[4], maxPrime = ip_App->GetMaxPrime();
   uint32_t  maxN = ip_AlternatingFactorialApp->GetMaxN();
      
   for (uint32_t pIdx=0; pIdx<ii_PrimesInList; pIdx+=4)
   {
      ps[0] = il_PrimeList[pIdx+0];
      ps[1] = il_PrimeList[pIdx+1];
      ps[2] = il_PrimeList[pIdx+2];
      ps[3] = il_PrimeList[pIdx+3];

      MpArithVec mp(ps);

      const MpResVec pOne = mp.one();

      MpResVec resN = pOne;
      MpResVec resFn = pOne;
      MpResVec resAfn = pOne;
      
      for (uint32_t n=2; n<=maxN; n++)
      {        
         resN = mp.add(resN, pOne);

         resFn = mp.mul(resFn, resN);
         
         if (resFn[0] == resAfn[0]) ip_AlternatingFactorialApp->ReportFactor(ps[0], n);
         if (resFn[1] == resAfn[1]) ip_AlternatingFactorialApp->ReportFactor(ps[1], n);
         if (resFn[2] == resAfn[2]) ip_AlternatingFactorialApp->ReportFactor(ps[2], n);
         if (resFn[3] == resAfn[3]) ip_AlternatingFactorialApp->ReportFactor(ps[3], n);
      
         resAfn = mp.sub(resFn, resAfn);
      }
      
      SetLargestPrimeTested(ps[3], 4);
      
      if (ps[3] >= maxPrime)
         break;
   }
}

void  AlternatingFactorialWorker::TestMiniPrimeChunk(uint64_t *miniPrimeChunk)
{
   FatalError("AlternatingFactorialWorker::TestMiniPrimeChunk not implemented");
}