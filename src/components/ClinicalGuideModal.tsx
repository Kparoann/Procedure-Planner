import { X } from "lucide-react";

interface ClinicalGuideModalProps {
  open: boolean;
  onClose: () => void;
}

export default function ClinicalGuideModal({ open, onClose }: ClinicalGuideModalProps) {
  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/45 p-4"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="Clinical Procedure Classification Guide"
    >
      <div
        className="w-full max-w-4xl max-h-[86vh] overflow-y-auto rounded-lg border border-sky-200 bg-white shadow-xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="sticky top-0 z-10 flex items-center justify-between border-b border-sky-100 bg-sky-50/95 px-5 py-3.5">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Clinical Procedure &amp; Perioperative Guide</h2>
            <p className="text-xs text-slate-600">
              Quick takeaways, perioperative phases, urgency, purpose, and coding elements
            </p>
          </div>
          <button
            onClick={onClose}
            aria-label="Close guide"
            className="rounded border border-sky-200 bg-white p-1.5 text-slate-600 hover:text-slate-900 hover:border-sky-300 transition-colors"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-5 space-y-6 text-xs text-slate-700 leading-relaxed">
          {/* Quick Takeaways */}
          <section>
            <h3 className="text-sm font-semibold text-slate-900 mb-2">Quick Takeaways</h3>
            <ul className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
              <li className="rounded border border-sky-100 bg-sky-50/60 p-3">
                <span className="font-semibold text-slate-900 block mb-0.5">Surgical vs. Medical Procedures</span>
                Surgical procedures involve an incision or operative manipulation to examine, repair, or remove tissue;
                medical procedures serve diagnostic or therapeutic goals, though modern minimally invasive care often
                blurs the boundary.
              </li>
              <li className="rounded border border-sky-100 bg-sky-50/60 p-3">
                <span className="font-semibold text-slate-900 block mb-0.5">Perioperative Continuum</span>
                Care spans <strong>Preoperative</strong> (assessment, optimization, planning),{" "}
                <strong>Intraoperative</strong> (real-time intervention &amp; guidance), and{" "}
                <strong>Postoperative</strong> (monitoring, complication check, discharge).
              </li>
              <li className="rounded border border-sky-100 bg-sky-50/60 p-3">
                <span className="font-semibold text-slate-900 block mb-0.5">Urgency Stratification</span>
                Procedures are classified as <strong>Emergent</strong>, <strong>Urgent</strong>, or{" "}
                <strong>Elective</strong> based on required intervention timing and patient stabilization.
              </li>
              <li className="rounded border border-sky-100 bg-sky-50/60 p-3">
                <span className="font-semibold text-slate-900 block mb-0.5">Specialty &amp; Approach</span>
                Encompasses Gastro, Cardiovascular, Musculoskeletal, OB/GYN, Reconstructive, Minimally Invasive,
                Noninvasive, and Interventional workflows tailored by approach (percutaneous, endoscopic, endovascular, or open).
              </li>
            </ul>
          </section>

          {/* Urgency & Purpose Tables */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <section className="rounded border border-sky-100 overflow-hidden">
              <div className="bg-sky-50 px-3.5 py-2 font-semibold text-slate-900 border-b border-sky-100">
                Classification by Urgency
              </div>
              <table className="w-full text-left border-collapse">
                <tbody className="divide-y divide-sky-100">
                  <tr>
                    <td className="px-3.5 py-2 font-semibold text-sky-800 whitespace-nowrap">Elective</td>
                    <td className="px-3.5 py-2">Scheduled in advance; delay does not significantly affect outcome.</td>
                  </tr>
                  <tr>
                    <td className="px-3.5 py-2 font-semibold text-amber-700 whitespace-nowrap">Urgent</td>
                    <td className="px-3.5 py-2">Performed within 24–48 hrs for acute conditions or organ/limb preservation.</td>
                  </tr>
                  <tr>
                    <td className="px-3.5 py-2 font-semibold text-rose-700 whitespace-nowrap">Emergent</td>
                    <td className="px-3.5 py-2">Immediate intervention to preserve life or control acute hemorrhage.</td>
                  </tr>
                </tbody>
              </table>
            </section>

            <section className="rounded border border-sky-100 overflow-hidden">
              <div className="bg-sky-50 px-3.5 py-2 font-semibold text-slate-900 border-b border-sky-100">
                Classification by Purpose
              </div>
              <table className="w-full text-left border-collapse">
                <tbody className="divide-y divide-sky-100">
                  <tr>
                    <td className="px-3.5 py-2 font-semibold text-slate-900 whitespace-nowrap">Diagnostic</td>
                    <td className="px-3.5 py-2">Definitive diagnosis or disease staging (biopsy, angiography, LP).</td>
                  </tr>
                  <tr>
                    <td className="px-3.5 py-2 font-semibold text-slate-900 whitespace-nowrap">Curative</td>
                    <td className="px-3.5 py-2">Treat or eradicate disease cause (ablation, embolization, drainage).</td>
                  </tr>
                  <tr>
                    <td className="px-3.5 py-2 font-semibold text-slate-900 whitespace-nowrap">Reconstructive</td>
                    <td className="px-3.5 py-2">Restore function or luminal patency (stent, TAVR, EVAR, vertebroplasty).</td>
                  </tr>
                  <tr>
                    <td className="px-3.5 py-2 font-semibold text-slate-900 whitespace-nowrap">Palliative / Exploratory</td>
                    <td className="px-3.5 py-2">Symptom relief (paracentesis, TIPS) or internal inspection.</td>
                  </tr>
                </tbody>
              </table>
            </section>
          </div>

          {/* Documentation & Coding Essentials */}
          <section className="rounded border border-sky-100 bg-sky-50/40 p-4">
            <h3 className="text-sm font-semibold text-slate-900 mb-2">
              Documentation &amp; Coding Essentials (CPT · ICD-10-PCS · SNOMED CT)
            </h3>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div>
                <div className="font-semibold text-slate-800 mb-1">Required Clinical Elements</div>
                <ul className="list-disc pl-4 space-y-0.5 text-slate-600">
                  <li>Procedure performed, primary purpose, and inpatient/outpatient setting</li>
                  <li>Anatomical site, laterality, and extent of tissue/organ manipulation</li>
                  <li>Approach (percutaneous, endoscopic, endovascular, open) and devices/grafts used</li>
                  <li>Underlying diagnosis supporting medical necessity</li>
                </ul>
              </div>
              <div>
                <div className="font-semibold text-slate-800 mb-1">Key Classification Axes</div>
                <ul className="list-disc pl-4 space-y-0.5 text-slate-600">
                  <li>
                    <strong>CPT (Cat I–III)</strong> &amp; <strong>HCPCS</strong>: Outpatient/professional reporting &amp;
                    supplies
                  </li>
                  <li>
                    <strong>ICD-10-PCS (7 chars)</strong>: Section · Body System · Root Operation (Drainage, Excision,
                    Dilation, Occlusion, Bypass, Extirpation) · Body Part · Approach · Device · Qualifier
                  </li>
                  <li>
                    <strong>SNOMED CT / ICHI</strong>: Standardized EHR clinical terminology &amp; international mapping
                  </li>
                </ul>
              </div>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
