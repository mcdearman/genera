# The caption dataset's selection (see src/Captions.idl):
#   perl tools/join-captions.pl <narratives.tsv> <labels.tsv> <extra> <count>
# Every image with a narrative, plus `extra` images that have only labels (-1:
# all of them), sorted by id (Open Images ids are random hex, so any run of
# lines is a random sample), the first `count` of them (0: all). Prints one
# JSON object a line: {"id": ..., "narratives": [...], "labels": "a photo of ..."}.
use strict; use warnings;
my ($narrFile, $labelFile, $extra, $count) = @ARGV;
my (%narr, %label);
open(my $n, '<', $narrFile) or die "narratives: $!";
while (<$n>) { chomp; my ($id, $c) = split /\t/, $_, 2; push @{$narr{$id}}, $c if defined $c } close $n;
open(my $l, '<', $labelFile) or die "labels: $!";
while (<$l>) { chomp; my ($id, $c) = split /\t/, $_, 2; $label{$id} = $c if defined $c } close $l;
my @ids = keys %narr;
if ($extra != 0) {
  my @more = sort grep { !exists $narr{$_} } keys %label;
  @more = @more[0 .. $extra - 1] if $extra > 0 && @more > $extra;
  push @ids, @more;
}
@ids = sort @ids;
@ids = @ids[0 .. $count - 1] if $count > 0 && @ids > $count;
sub esc { my $s = shift; $s =~ s/(["\\])/\\$1/g; $s }
for my $id (@ids) {
  my $ns = join(', ', map { "\"$_\"" } @{$narr{$id} // []});
  my $lc = esc($label{$id} // 'a photo');
  print "{\"id\": \"$id\", \"narratives\": [$ns], \"labels\": \"$lc\"}\n";
}
