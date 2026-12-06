use roomeq_model::SystemModel;

#[derive(Debug, Clone, Copy)]
pub(super) struct ChannelLayout {
    pub(super) name: &'static str,
    pub(super) mains: &'static [&'static str],
    pub(super) has_lfe: bool,
    pub(super) heights: &'static [&'static str],
}

impl ChannelLayout {
    pub(super) fn system_model(&self) -> SystemModel {
        if self.mains.len() <= 2 && self.heights.is_empty() {
            SystemModel::Stereo
        } else {
            SystemModel::HomeCinema
        }
    }
}
